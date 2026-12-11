"""Model and data loading for the scripts (the same steps as section 5 of the v3 notebook)."""
import os

import numpy as np
import torch

from .data import load_gsm8k_items, split_train_val
from .utils import DEVICE


def load_model(model_name, dtype="float16", device=DEVICE):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=getattr(torch, dtype)).to(device).eval()
    model.requires_grad_(False)
    return tok, model


def load_data(tok, val_size=200, test_size=1319):
    train_all = load_gsm8k_items(tok, "train")
    train, val = split_train_val(train_all, val_size, seed=0)
    test = load_gsm8k_items(tok, "test")[:test_size]
    return train, val, test


def results_dir(root, model_name, study):
    d = os.path.join(root, model_name.split("/")[-1], study)
    os.makedirs(d, exist_ok=True)
    return d
