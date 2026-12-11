"""Safe mutation scaling (Lehman et al. 2017), gradient-free variant, on top of EGGROLL.

Idea: some layers change the model's output a lot for a tiny random perturbation, others barely change it. Perturbing
every layer with the same sigma wrecks the sensitive ones. Here every Linear layer l gets a multiplier m_l, so its
perturbation is (m_l * sigma / sqrt(R)) * A B^T, and m_l is proportional to sensitivity_l ** -alpha:

    sensitivity_l = how much the output logits move per unit of sigma when ONLY layer l is perturbed (forward passes only)

Multipliers are normalised so the parameter-weighted mean of m is 1, i.e. the average per-weight sigma equals the
baseline's.

What is in this file, in the order the code runs:
    SensitivityProbe         measures sensitivity_l for every layer (one forward pass per layer)
    get_sensitivities        probe once, then reuse the result from a JSON cache (same prompts and noise for every seed)
    compute_multipliers      sensitivities -> multipliers m_l
    column scaling           optional finer level: one factor per INPUT feature of a layer (activation_rms,
                             compute_column_scales, get_column_scales)
    SafeLowRankPerturbation  applies m_l (and the column factors) to the perturbation
    SafeSGDUpdate            applies m_l to the weight update
    SafeEggrollES            glues the four together; drop-in replacement for EggrollES
    ChunkedTrainer           the repo's trainer plus: a final evaluation, a per-step signal log, optional chunked generation
    sweep_metrics            analysis for the sigma sweep (Experiment A)

Nothing in the repo is edited: this module plugs into the existing extension points
(LowRankPerturbation.scale, SGDUpdate, EggrollES, EggrollTrainer).
"""

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass

import torch

from egg.es import EggrollES, LowRankNoise, LowRankPerturbation, SGDUpdate, ZScoreFitness, linear_layers
from egg.trainer import EggrollTrainer


@dataclass
class SMSConfig:
    alpha: float = 1.0  # m_l ~ sensitivity_l ** -alpha. 0 = baseline, 1 = equal output change per layer, 0.5 = gentler
    clip_lo: float = 0.1  # multipliers are clipped to roughly [clip_lo, clip_hi] (the final renormalise can nudge them)
    clip_hi: float = 10.0
    scale_update: bool = True  # also scale the weight update by m_l (False = only the perturbation is scaled)
    refresh_every: int = 0  # re-estimate sensitivities every k ES steps; 0 = estimate once, before step 0
    probe_pop: int = 8  # perturbation copies per probe prompt (even: antithetic pairs)
    probe_prompts: int = 8  # prompts used by the probe: always the same ones, whatever the training seed
    probe_rank: int = 16  # the probe uses a higher rank than training: same E||dW||^2, far less variance
    probe_sigma: float = 1e-3  # sigma the probe measures at. Fixed, so one cached probe serves every run and every sigma
    probe_last_k: int = 8  # compare the logits of the last k prompt positions
    probe_seed: int = 12345  # noise seed of the probe, independent of the training seed
    sens_cache: str = ""  # JSON file: sensitivities are loaded from it if it matches this probe, else probed and saved
    report: str = "sms_report.json"  # per-layer sensitivities and multipliers are written here
    col_alpha: float = 0.0  # column scaling: c_j ~ rms(input feature j) ** -col_alpha inside every layer. 0 = off
    col_cache: str = ""  # .pt file for the per-feature activation sizes (same probe prompts for every seed)


class SafeLowRankPerturbation(LowRankPerturbation):
    """LowRankPerturbation with a per-layer multiplier (self.mult: {layer: float}, missing = 1) and optional per-column
    factors (self.col: {layer: [in] tensor}). With columns, member i sees W + scale * A_i (B_i * c)^T: column j of the
    mutation is multiplied by c_j. It stays low-rank (computed as ((x * c) B_i) A_i^T), so it costs no extra memory."""

    def __init__(self, layers, sigma, rank):
        super().__init__(layers, sigma, rank)
        self.mult, self.col = {}, {}

    def hook(self, mod, inp, out):
        if mod in self.noise:
            A, B = self.noise[mod]
            x = inp[0].reshape(len(A), -1, inp[0].shape[-1])
            c = self.col.get(mod)
            if c is not None:
                x = x * c
            return out + (self.scale(mod) * (x @ B) @ A.transpose(1, 2)).view(out.shape)

    def scale(self, layer):
        return super().scale(layer) * self.mult.get(layer, 1.0)


class SafeSGDUpdate(SGDUpdate):
    """SGDUpdate whose per-layer step is multiplied by the same m_l (if enabled), so sensitive layers also move less."""

    def __init__(self, lr, rank, mult, enabled=True, col=None):
        super().__init__(lr, rank)
        self.mult, self.enabled, self.col = mult, enabled, ({} if col is None else col)

    @torch.no_grad()
    def __call__(self, noise, weights):
        for layer, (A, B) in noise.items():
            f = weights.to(device=A.device, dtype=torch.float32)
            step = self.lr / (len(f) * self.rank**0.5) * torch.einsum("n,nor,nir->oi", f, A.float(), B.float())
            if self.enabled:
                step = step * self.mult.get(layer, 1.0)
                c = self.col.get(layer)
                if c is not None:
                    step = step * c.to(device=step.device, dtype=step.dtype)[None, :]
            layer.weight += step.to(layer.weight.dtype)


def compute_multipliers(sens, numel, alpha=1.0, clip=(0.1, 10.0)):
    """sens, numel: [L] tensors. Returns [L] multipliers ~ sens ** -alpha with parameter-weighted mean exactly 1."""
    sens, numel = sens.double(), numel.double()
    pos = sens[sens > 0]
    floor = 1e-3 * pos.median() if len(pos) else torch.tensor(1.0, dtype=torch.double)  # zero-effect layers: no inf
    m = torch.nan_to_num(sens, nan=0.0).clamp_min(floor) ** -alpha
    mean = lambda x: (x * numel).sum() / numel.sum()
    for _ in range(3):  # normalise, clip, repeat
        m = (m / mean(m)).clamp(*clip)
    return (m / mean(m)).float()


def probe_prompts(train_dataset, n):
    """The last n rows of the UNSHUFFLED train split, as token-id lists: identical for every training seed."""
    rows = train_dataset.select(range(len(train_dataset) - n, len(train_dataset)))
    return [list(ids) for ids in rows["input_ids"]]


class SensitivityProbe:
    """Forward-pass-only sensitivity: perturb ONE layer at a time with the repo's own low-rank noise and measure the RMS
    L2 change of the output logits (last k prompt positions), divided by sigma. Layer l = one forward pass."""

    def __init__(self, model, tokenizer, layers, input_ids, sigma, pop=8, rank=16, last_k=8, seed=12345):
        assert pop % 2 == 0, "probe_pop must be even (antithetic pairs)"
        self.model, self.tokenizer, self.layers, self.input_ids = model, tokenizer, layers, input_ids
        self.sigma, self.pop, self.rank, self.last_k, self.seed = sigma, pop, rank, last_k, seed

    def meta(self):
        """Everything the result depends on; a cached result is reused only if this matches exactly."""
        prompts = hashlib.sha1(json.dumps(self.input_ids).encode()).hexdigest()[:12]
        return {"sigma": self.sigma, "pop": self.pop, "rank": self.rank, "last_k": self.last_k, "seed": self.seed,
                "n_prompts": len(self.input_ids), "prompts_sha1": prompts}

    def logits(self, ids, mask):
        try:
            out = self.model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=self.last_k).logits
        except TypeError:  # model without logits_to_keep: compute everything, keep the tail
            out = self.model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        return out[:, -self.last_k:].float().flatten(1)

    @torch.no_grad()
    def estimate(self, sigma=None, seed=None, mult=None):
        """[L] sensitivities. sigma / seed override the defaults (used by scripts/probe_check.py). With mult given, each
        layer is perturbed at mult_l * sigma, which shows how even the output change is AFTER scaling."""
        sigma = self.sigma if sigma is None else sigma
        seed = self.seed if seed is None else seed
        device = next(self.model.parameters()).device
        enc = self.tokenizer.pad({"input_ids": self.input_ids}, padding_side="left", return_tensors="pt")
        ids = enc["input_ids"].to(device).repeat(self.pop, 1)  # rows grouped by member, as the hook requires
        mask = enc["attention_mask"].to(device).repeat(self.pop, 1)
        base = self.logits(ids, mask)  # same batch shape as the perturbed passes, so the kernels match
        dtype = next(self.model.parameters()).dtype
        noise = LowRankNoise(self.pop, self.rank, seed=seed, dtype=dtype)  # fresh generator: same directions each call
        pert = SafeLowRankPerturbation(self.layers, sigma, self.rank)  # own hooks, removed again below
        pert.mult = dict(mult or {})
        sens = []
        try:
            for layer in self.layers:
                pert.set({layer: noise.sample(layer)})
                delta = (self.logits(ids, mask) - base).pow(2).sum(-1).mean().sqrt()
                sens.append(delta.item() / sigma)
        finally:
            pert.remove()
        return torch.tensor(sens)


def get_sensitivities(probe, names, cache=""):
    """(sens [L], source). Loads the cache if it was written by an identical probe on the same layers, else runs the
    probe and writes the cache. source is 'cache' or 'probe'."""
    meta = {**probe.meta(), "layers": names}
    if cache and os.path.exists(cache):
        with open(cache) as f:
            saved = json.load(f)
        if saved.get("meta") == meta:
            return torch.tensor(saved["sens"]), "cache"
        print(f"[sms] {cache} was made with a different probe setup or model: probing again", flush=True)
    sens = probe.estimate().cpu()
    if cache:
        os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
        with open(cache, "w") as f:
            json.dump({"meta": meta, "sens": sens.tolist()}, f)
    return sens, "probe"


@torch.no_grad()
def activation_rms(model, layers, input_ids):
    """Per layer, the RMS of every input feature over all tokens of the given prompts (unpadded, one prompt per forward
    pass). Returns a list of [in] float tensors on the CPU."""
    device = next(model.parameters()).device
    sums = [torch.zeros(l.in_features, dtype=torch.float64, device=device) for l in layers]
    count = [0]
    index = {l: i for i, l in enumerate(layers)}

    def pre(mod, inp):
        x = inp[0].reshape(-1, inp[0].shape[-1]).double()
        sums[index[mod]] += x.pow(2).sum(0)

    handles = [l.register_forward_pre_hook(pre) for l in layers]
    try:
        for ids in input_ids:
            t = torch.tensor([list(ids)], device=device)
            count[0] += t.shape[1]
            try:
                model(input_ids=t, use_cache=False, logits_to_keep=1)
            except TypeError:
                model(input_ids=t, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return [(s / count[0]).sqrt().float().cpu() for s in sums]


def compute_column_scales(rms, alpha=0.5, clip=(0.1, 10.0)):
    """rms: [in] activation size per input feature of one layer. Returns [in] factors c ~ rms ** -alpha, normalised so
    the layer's expected output change is unchanged: sum_j (c_j rms_j)^2 == sum_j rms_j^2. The layer multiplier from
    the probe therefore stays valid; columns only redistribute the noise WITHIN the layer (alpha=1: every input
    feature moves the output equally; alpha=0: all ones)."""
    r = rms.double()
    pos = r[r > 0]
    r = r.clamp_min(1e-3 * pos.median() if len(pos) else 1.0)
    total = r.pow(2).sum()
    norm = lambda c: c * (total / (c * r).pow(2).sum()).sqrt()
    c = r ** -alpha
    for _ in range(3):
        c = norm(c).clamp(*clip)
    return norm(c).float()


def get_column_scales(model, layers, names, input_ids, alpha, clip=(0.1, 10.0), cache=""):
    """({layer: [in] factors on the layer's device and dtype}, source). The activation sizes are cached in a .pt file
    (they depend only on the model and the prompts), the factors are recomputed from them for any alpha."""
    meta = {"layers": names, "prompts_sha1": hashlib.sha1(json.dumps([list(x) for x in input_ids]).encode()).hexdigest()[:12]}
    rms, source = None, "forward passes"
    if cache and os.path.exists(cache):
        saved = torch.load(cache)
        if saved.get("meta") == meta:
            rms, source = saved["rms"], "cache"
    if rms is None:
        rms = activation_rms(model, layers, input_ids)
        if cache:
            os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
            torch.save({"meta": meta, "rms": rms}, cache)
    cols = {l: compute_column_scales(r, alpha, clip).to(device=l.weight.device, dtype=l.weight.dtype)
            for l, r in zip(layers, rms)}
    return cols, source


def column_summary(cols, rms_source):
    """One line: how uneven the column factors are (per layer max/min, then the median over layers)."""
    spread = torch.tensor([(c.float().max() / c.float().min()).item() for c in cols.values()])
    lo = min(c.float().min().item() for c in cols.values())
    hi = max(c.float().max().item() for c in cols.values())
    return (f"column scaling: activation sizes from {rms_source} | factors min/max over all layers {lo:.2f}/{hi:.2f} "
            f"| max/min within a layer: median {spread.median():.1f}x, largest {spread.max():.1f}x")


class SafeEggrollES(EggrollES):
    """EggrollES that (re)estimates per-layer sensitivities before perturb() and keeps self.perturbation.mult current."""

    def __init__(self, layers, noise, perturbation, fitness, update, probe, cfg, names):
        super().__init__(layers, noise, perturbation, fitness, update)
        self.probe, self.cfg, self.names = probe, cfg, names
        self.numel = torch.tensor([float(l.weight.numel()) for l in layers])
        self.t, self.history = 0, []

    @classmethod
    def from_config(cls, model, tokenizer, config, cfg, probe_input_ids, layers=None):
        layers = layers if layers is not None else linear_layers(model)
        names = {m: n for n, m in model.named_modules()}
        perturbation = SafeLowRankPerturbation(layers, config.sigma, config.rank)
        update = SafeSGDUpdate(config.lr, config.rank, perturbation.mult, cfg.scale_update, col=perturbation.col)
        probe = SensitivityProbe(model, tokenizer, layers, probe_input_ids[: cfg.probe_prompts], sigma=cfg.probe_sigma,
                                 pop=cfg.probe_pop, rank=cfg.probe_rank, last_k=cfg.probe_last_k, seed=cfg.probe_seed)
        if cfg.col_alpha > 0:
            cols, source = get_column_scales(model, layers, [names[l] for l in layers], probe.input_ids, cfg.col_alpha,
                                             (cfg.clip_lo, cfg.clip_hi), cfg.col_cache)
            perturbation.col.update(cols)  # same dict object the update holds
            print(f"[sms] {column_summary(cols, source)} (col_alpha={cfg.col_alpha})", flush=True)
        return cls(layers, LowRankNoise(config.population, config.rank, config.seed), perturbation, ZScoreFitness(),
                   update, probe, cfg, [names[l] for l in layers])

    def refresh(self):
        t0 = time.time()
        if self.t == 0:  # the cache describes the starting weights, so it is only valid before the first update
            sens, source = get_sensitivities(self.probe, self.names, self.cfg.sens_cache)
        else:
            sens, source = self.probe.estimate().cpu(), "probe"
        mult = compute_multipliers(sens, self.numel, self.cfg.alpha, (self.cfg.clip_lo, self.cfg.clip_hi))
        self.perturbation.mult.clear()  # same dict object the update holds
        self.perturbation.mult.update({l: m.item() for l, m in zip(self.layers, mult)})
        self.history.append({"step": self.t, "source": source, "layers": [
            {"name": n, "shape": list(l.weight.shape), "sens": s.item(), "mult": m.item()}
            for n, l, s, m in zip(self.names, self.layers, sens, mult)]})
        self.summary(sens, mult, time.time() - t0, source)
        with open(self.cfg.report, "w") as f:
            json.dump({"config": asdict(self.cfg), "refreshes": self.history}, f)

    def summary(self, sens, mult, seconds, source="probe"):
        order = sens.argsort(descending=True)
        row = lambda i: f"{self.names[i]} sens={sens[i]:.3g} mult={mult[i]:.2f}"
        w = self.numel / self.numel.sum()
        how = f"probed {len(sens)} layers in {seconds:.0f}s" if source == "probe" else f"{len(sens)} layers from cache"
        print(f"[sms] step {self.t}: {how} | sensitivity min/median/max "
              f"{sens.min():.3g}/{sens.median():.3g}/{sens.max():.3g} (spread {sens.max() / sens.min().clamp_min(1e-12):.1f}x) "
              f"| multiplier min/median/max {mult.min():.2f}/{mult.median():.2f}/{mult.max():.2f} "
              f"| {w[mult < 1].sum():.0%} of weights get mult<1 | weight-space RMS multiplier {(w * mult**2).sum().sqrt():.2f}",
              flush=True)
        print("[sms]   most sensitive : " + " | ".join(row(i) for i in order[:3].tolist()), flush=True)
        print("[sms]   least sensitive: " + " | ".join(row(i) for i in order[-3:].tolist()), flush=True)

    def perturb(self):
        if self.t == 0 or (self.cfg.refresh_every and self.t % self.cfg.refresh_every == 0):
            self.refresh()
        self.t += 1
        super().perturb()


class ChunkedTrainer(EggrollTrainer):
    """EggrollTrainer with three additions, used for the baseline and for SMS alike:
    1. one more evaluation after the last step (the original loop never evaluates the final weights);
    2. each step also logs member_std, the spread of the members' mean rewards. 0 means every member scored the same,
       the z-scored fitness is all zeros and that step changes nothing;
    3. gen_batch > 0 caps the rows per generate() call by splitting the step's prompts into groups (for small GPUs);
    4. every evaluation keeps the per-question rewards; with eval_out set they are written to that JSON file, so two
       methods can be compared question by question (scripts/analyze.py);
    5. on a GPU, each step also logs mem_gb, the peak GPU memory so far."""

    def __init__(self, *args, gen_batch=0, eval_out="", **kwargs):
        super().__init__(*args, **kwargs)
        self.gen_batch, self.eval_out, self.evals = gen_batch, eval_out, {}

    def evaluate(self):
        r = torch.cat([self.rewards(b) for b in self.eval_dataset.iter(batch_size=self.args.eval_batch_size)])
        self.last_eval = r.tolist()
        return r.mean().item()

    def eval_and_log(self, step):
        self.log(step, test_reward=self.evaluate())
        self.evals[str(step)] = self.last_eval
        if self.eval_out:
            os.makedirs(os.path.dirname(os.path.abspath(self.eval_out)), exist_ok=True)
            with open(self.eval_out, "w") as f:
                json.dump({"steps": self.args.steps, "evals": self.evals}, f)

    def rewards(self, batch, repeats=1):
        M = len(batch["input_ids"])
        per = max(1, self.gen_batch // repeats) if self.gen_batch else M
        if per >= M:
            return super().rewards(batch, repeats)
        parts = [super(ChunkedTrainer, self).rewards({k: v[s:s + per] for k, v in batch.items()}, repeats).view(repeats, -1)
                 for s in range(0, M, per)]
        return torch.cat(parts, 1).reshape(-1)  # back to the copy-major layout the caller expects

    def train(self):
        N, M = self.args.population, self.args.prompts_per_step
        batches, t0 = self.batches(), time.time()
        for step in range(self.args.steps):
            if self.eval_dataset is not None and step % self.args.eval_every == 0:
                self.eval_and_log(step)
            self.es.perturb()
            rewards = self.rewards(next(batches), repeats=N).view(N, M)
            self.es.step(rewards)
            extra = {"mem_gb": torch.cuda.max_memory_allocated() / 2**30} if torch.cuda.is_available() else {}
            self.log(step, train_reward=rewards.mean().item(), member_std=rewards.mean(1).std().item(),
                     minutes=(time.time() - t0) / 60, **extra)
        if self.eval_dataset is not None:
            self.eval_and_log(self.args.steps)


def sweep_metrics(R, r0):
    """Experiment A. R [N, P]: rewards of N perturbed members (member i and i + N/2 are an antithetic pair) on P
    prompts. r0 [P]: rewards of the unperturbed model on the same prompts.

    pop_acc      mean accuracy of the perturbed members: how much of the model survives the mutation
    collapse     share of members that lost more than half of the unperturbed accuracy
    break_rate   share of (member, prompt) outcomes that went right -> wrong
    fix_rate     share that went wrong -> right
    flip         share that changed at all
    tied_pairs   share of antithetic pairs with identical scores (they contribute nothing to the update)
    reliability  split the prompts into two random halves, compute each pair's score gap on both halves and correlate
                 them across pairs (mean of 200 splits). 0 = the gaps are noise, 1 = they reproduce exactly. This is
                 the signal an ES update is built from."""
    R, r0 = R.double(), r0.double()
    N, P = R.shape
    member, acc0 = R.mean(1), r0.mean().item()
    right, wrong = r0 > 0.5, r0 <= 0.5
    gap = lambda cols: R[: N // 2][:, cols].mean(1) - R[N // 2:][:, cols].mean(1)
    g, cors = torch.Generator().manual_seed(0), []
    for _ in range(200):
        perm = torch.randperm(P, generator=g)
        a, b = gap(perm[: P // 2]), gap(perm[P // 2:])
        cors.append(torch.corrcoef(torch.stack([a, b]))[0, 1].item() if a.std() > 0 and b.std() > 0 else 0.0)
    return {
        "acc0": acc0, "pop_acc": member.mean().item(), "pop_acc_se": (member.std() / N**0.5).item(),
        "collapse": (member < 0.5 * acc0).double().mean().item(),
        "break_rate": (R[:, right] < 0.5).double().mean().item() if right.any() else 0.0,
        "fix_rate": (R[:, wrong] > 0.5).double().mean().item() if wrong.any() else 0.0,
        "flip": (R != r0).double().mean().item(),
        "tied_pairs": (gap(torch.arange(P)) == 0).double().mean().item(),
        "member_std": member.std().item(), "reliability": sum(cors) / len(cors),
    }
