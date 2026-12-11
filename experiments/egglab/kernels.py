"""Qwen3.5's linear-attention layers can run on fast packages (flash-linear-attention, causal-conv1d) or on
transformers' pure-PyTorch reference code. KernelSwitch switches between them, and check_kernels uses the fast
ones only if they match the reference on random inputs and on real prompts."""
import importlib
import importlib.util
import inspect
import time

import numpy as np
import torch
import torch.nn.functional as F

from .utils import DEVICE, sync

KERNEL_FUNCS = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn", "causal_conv1d_update")

class KernelSwitch:
    """Switches Qwen3.5's linear-attention functions between the fast packages (flash-linear-attention,
    causal-conv1d) and transformers' pure-PyTorch reference. The two are always switched together, because
    the fast kernels store the recurrent state in a different layout from the reference."""

    def __init__(self):
        try:
            self.mod = importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
        except ImportError:
            self.mod = None
        self.fast, self.ref, self.available = {}, {}, {}
        for f in KERNEL_FUNCS:
            fn = getattr(self.mod, f, None) if self.mod else None
            if fn is None:
                continue
            self.fast[f], self.ref[f] = fn, inspect.unwrap(fn)
            pkg = "fla" if "gated_delta" in f else "causal_conv1d"
            try:
                nl = inspect.getclosurevars(fn).nonlocals
                found = nl["is_new_implementation"] if "is_new_implementation" in nl else importlib.util.find_spec(pkg) is not None
            except Exception:
                found = importlib.util.find_spec(pkg) is not None
            self.available[f] = bool(found) and self.fast[f] is not self.ref[f]
        self.mode = "fast" if any(self.available.values()) else "reference"

    def set(self, mode):
        for f in self.fast:
            setattr(self.mod, f, self.fast[f] if mode == "fast" else self.ref[f])
        self.mode = mode

def kernel_unit_error(ks, B=4, T=37, H=16, K=128, V=128, decode_steps=3):
    """Prefill (chunk kernel) then a few decode steps (recurrent kernel) on random inputs, fast vs reference.
    Returns the largest output difference relative to the output scale."""
    g0 = torch.Generator(device=DEVICE).manual_seed(0)
    dt = torch.float16
    def rnd(*s):
        return torch.randn(*s, generator=g0, device=DEVICE)
    q, k, v = rnd(B, T + decode_steps, H, K).to(dt), rnd(B, T + decode_steps, H, K).to(dt), rnd(B, T + decode_steps, H, V).to(dt)
    beta = torch.sigmoid(rnd(B, T + decode_steps, H)).to(dt)
    g = -F.softplus(rnd(B, T + decode_steps, H)) * 0.5
    outs = {}
    for mode in ("reference", "fast"):
        ks.set(mode)
        chunk, rec = getattr(ks.mod, "torch_chunk_gated_delta_rule"), getattr(ks.mod, "torch_recurrent_gated_delta_rule")
        o, st = chunk(q[:, :T], k[:, :T], v[:, :T], g=g[:, :T], beta=beta[:, :T], initial_state=None,
                      output_final_state=True, use_qk_l2norm_in_kernel=True)
        os_ = [o.float()]
        for t in range(T, T + decode_steps):
            o, st = rec(q[:, t:t + 1], k[:, t:t + 1], v[:, t:t + 1], g=g[:, t:t + 1], beta=beta[:, t:t + 1],
                        initial_state=st, output_final_state=True, use_qk_l2norm_in_kernel=True)
            os_.append(o.float())
        outs[mode] = torch.cat(os_, 1)
    ref, fast = outs["reference"], outs["fast"]
    return float((fast - ref).abs().max() / (ref.abs().max() + 1e-6))


def check_kernels(ctx, items, max_new_tokens=256, n_check=64, max_rel_err=2e-2, max_acc_diff=0.08):
    """Compares the fast and reference kernels (unit error on random inputs, then accuracy, identical completions and
    time on n_check real prompts) and switches to the fast ones only if they agree. Returns a report dict."""
    ks = ctx.kernels
    report = dict(importable={k: bool(v) for k, v in ks.available.items()})
    if DEVICE == "cuda" and any(ks.available.values()):
        try:
            report["kernel_rel_err"] = kernel_unit_error(ks)
        except Exception as e:
            report["kernel_rel_err"], report["kernel_error"] = float("inf"), repr(e)[:500]
        res = {}
        try:                                            # warm-up: Triton compiles the fast kernels on first use
            ks.set("fast")
            ctx.eval_models(items[:16], 32, rows_max=16)
        except Exception as e:
            res["fast"] = dict(error=repr(e)[:500])
        for mode in ("reference", "fast"):
            if mode in res:
                continue
            ks.set(mode)
            sync()
            t0 = time.time()
            try:
                r = ctx.eval_models(items[:n_check], max_new_tokens, rows_max=n_check)[0]
                sync()
                res[mode] = dict(acc=r["acc"], trunc=r["trunc"], sec=time.time() - t0, comps=r["comps"])
            except Exception as e:
                res[mode] = dict(error=repr(e)[:500])
        ok = (all("acc" in r for r in res.values()) and len(res) == 2 and report["kernel_rel_err"] < max_rel_err
              and abs(res["fast"]["acc"] - res["reference"]["acc"]) <= max_acc_diff)
        for mode, r in res.items():
            report[mode] = {k: v for k, v in r.items() if k != "comps"}
        if ok:
            report["same_completion"] = float(np.mean([a == b for a, b in zip(res["fast"]["comps"], res["reference"]["comps"])]))
            report["speedup"] = res["reference"]["sec"] / res["fast"]["sec"]
        ks.set("fast" if ok else "reference")
    else:
        ks.set("reference")
    report["mode"] = ks.mode
    return report
