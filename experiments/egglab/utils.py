"""Small device and serialisation helpers."""
import gc

import numpy as np
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def reset_peak():
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()


def peak_gb():
    return torch.cuda.max_memory_allocated() / 2**30 if DEVICE == "cuda" else 0.0


def free_memory():
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


def bits(a):
    """Boolean array -> compact '0101' string (used to store per-question results in JSON)."""
    return "".join("1" if x else "0" for x in a)


def unbits(s):
    return np.frombuffer(s.encode(), dtype=np.uint8) == ord("1")
