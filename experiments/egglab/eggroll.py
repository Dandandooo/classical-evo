"""EGGROLL (Sarkar et al., 2026) for several independent runs that share one frozen model."""
import math
import re

import numpy as np
import torch
import torch.nn as nn

from .utils import free_memory

class MultiRunEggroll:
    """EGGROLL low-rank evolution strategies for S independent runs sharing one frozen base model.

    Every decoder nn.Linear (weight W, out x in) gets a forward hook. For the rows that belong to run s it adds
      (a) the run's accumulated ES update:          x @ D_s                       (D_s: in x out)
      (b) during ES steps, member i's noise:        s_i * sigma_s/sqrt(r_s) * (x B_p) A_p^T
    with A_p (out x r_s), B_p (in x r_s) Gaussian, members 2p and 2p+1 an antithetic pair (s_i = +1, -1).
    Rows are run-major: row = s * rows_per_run + k; during ES steps k = member * M + prompt.

    The base weights are never modified, so all runs in a group share one generate() call and are exactly
    independent of each other. Runs may differ in selection method, seed, sigma, learning rate and rank
    (lower ranks are zero-padded to the group's largest rank).

    Update: D_s += lr/(N sqrt(r)) * sum_p (z_2p - z_2p+1) B_p A_p^T, computed in float32 and stored in the model
    dtype. D_s has the same magnitude as one step (1e-4..1e-3), so storing it in float16 loses nothing; v2 had to
    keep a float32 copy because it added the steps to the (much larger) weights instead.
    """

    def __init__(self, model, include=r"(^|\.)layers\.\d+(\.|$)", exclude=("lm_head", "visual", "vision", "mtp")):
        pat = re.compile(include)
        self.layers = [(n, m) for n, m in model.named_modules()
                       if isinstance(m, nn.Linear) and pat.search(n) and not any(e in n for e in exclude)]
        assert self.layers, "no nn.Linear layers matched; check the include/exclude patterns"
        self.shapes = [tuple(m.weight.shape) for _, m in self.layers]          # (out, in)
        self.n_params = sum(o * i for o, i in self.shapes)
        self.dim_sum = sum(o + i for o, i in self.shapes)
        w = self.layers[0][1].weight
        self.dtype, self.device = w.dtype, w.device
        self.S, self.D, self.A, self.B, self.factor_key = 0, None, None, None, None
        self.use_delta = self.use_pert = False
        self.n_rows = 0
        self.handles = [m.register_forward_hook(self._hook(i)) for i, (_, m) in enumerate(self.layers)]

    def _hook(self, li):
        def hook(mod, inputs, out):
            if not (self.use_delta or self.use_pert):
                return None
            x = inputs[0]
            if x.shape[0] != self.n_rows:
                raise RuntimeError(f"{self.layers[li][0]} received {x.shape[0]} rows, expected {self.n_rows}; "
                                   "rows cannot be mapped to runs")
            fin = x.shape[-1]
            if self.use_delta:
                out = out + torch.bmm(x.reshape(self.S, -1, fin), self.D[li]).view(out.shape)
            if self.use_pert:
                h = torch.bmm(x.reshape(self.SP, -1, fin), self.B[li])                 # (S*P, 2*M*T, r)
                r = h.shape[-1]
                h = (h.view(self.SP, 2, -1, r) * self.sign).view(self.SP, -1, r)       # antithetic signs
                out = out + torch.bmm(h, self.A[li].transpose(1, 2)).view(out.shape)
            return out
        return hook

    def setup(self, S):
        """Starts a group of S runs, all at the base model."""
        self.release()
        self.S = S
        self.D = [torch.zeros(S, i, o, dtype=self.dtype, device=self.device) for o, i in self.shapes]

    def release(self):
        self.use_delta = self.use_pert = False
        self.S, self.D, self.A, self.B, self.factor_key = 0, None, None, None, None
        free_memory()

    @torch.no_grad()
    def sample(self, runs, step, N):
        """Draws this step's antithetic noise. runs: one dict (seed, sigma, rank) per run in the group.
        A run's noise depends only on its own seed and the step, so runs with equal seeds see identical noise."""
        assert len(runs) == self.S and N % 2 == 0, "population must be even (antithetic pairs)"
        P, r_max = N // 2, max(int(r["rank"]) for r in runs)
        key = (self.S, P, r_max, tuple(int(r["rank"]) for r in runs))
        if self.factor_key != key:
            self.A = self.B = None
            self.A = [torch.zeros(self.S * P, o, r_max, dtype=self.dtype, device=self.device) for o, i in self.shapes]
            self.B = [torch.zeros(self.S * P, i, r_max, dtype=self.dtype, device=self.device) for o, i in self.shapes]
            self.factor_key = key
        self.N, self.P, self.SP = N, P, self.S * P
        self.ranks = [int(r["rank"]) for r in runs]
        self.scales = [float(r["sigma"]) / math.sqrt(int(r["rank"])) for r in runs]
        for s, run in enumerate(runs):
            g = torch.Generator(device=self.device).manual_seed(int(run["seed"]) * 1_000_003 + int(step))
            rs, sl = self.ranks[s], slice(s * P, (s + 1) * P)
            for li, (o, i) in enumerate(self.shapes):
                A = torch.randn(P, o, rs, generator=g, device=self.device, dtype=self.dtype)
                B = torch.randn(P, i, rs, generator=g, device=self.device, dtype=self.dtype)
                self.A[li][sl, :, :rs] = A
                self.B[li][sl, :, :rs] = (B.float() * self.scales[s]).to(self.dtype)
        self.sign = torch.tensor([1.0, -1.0], dtype=self.dtype, device=self.device).view(1, 2, 1, 1)

    @torch.no_grad()
    def update(self, s, z, lr):
        """Applies run s's ES step for shaped fitness z (length N). Returns the RMS change per weight."""
        P, rs = self.P, self.ranks[s]
        sl = slice(s * P, (s + 1) * P)
        z = np.asarray(z, dtype=np.float64)
        w = torch.tensor(z[0::2] - z[1::2], dtype=torch.float32, device=self.device)
        coef = lr / (self.N * math.sqrt(rs) * self.scales[s])       # B is stored multiplied by sigma/sqrt(r)
        sq = torch.zeros((), dtype=torch.float32, device=self.device)
        for li, (o, i) in enumerate(self.shapes):
            A = self.A[li][sl, :, :rs].float()
            B = self.B[li][sl, :, :rs].float()
            Aw = (A * w.view(-1, 1, 1)).permute(1, 0, 2).reshape(o, -1)        # (out, P*r)
            Bf = B.permute(1, 0, 2).reshape(i, -1)                             # (in, P*r)
            Ut = (Bf @ Aw.T).mul_(coef)                                        # (in, out)
            sq += Ut.pow(2).sum()
            self.D[li][s].copy_((self.D[li][s].float() + Ut).to(self.dtype))
        return math.sqrt(float(sq) / self.n_params)

    @torch.no_grad()
    def drift(self, s):
        """RMS distance per weight between run s and the base model (same unit as sigma)."""
        sq = sum(self.D[li][s].float().pow(2).sum() for li in range(len(self.shapes)))
        return math.sqrt(float(sq) / self.n_params)

    def get_delta(self, s):
        return [self.D[li][s].to("cpu", copy=True) for li in range(len(self.shapes))]

    @torch.no_grad()
    def set_delta(self, s, delta=None):
        for li in range(len(self.shapes)):
            if delta is None:
                self.D[li][s].zero_()
            else:
                self.D[li][s].copy_(delta[li].to(self.device))

    def buffer_bytes(self):
        el = torch.finfo(self.dtype).bits // 8
        d = sum(t.numel() for t in self.D) * el if self.D else 0
        f = (sum(t.numel() for t in self.A) + sum(t.numel() for t in self.B)) * el if self.A else 0
        return dict(update=d, noise=f)
