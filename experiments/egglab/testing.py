"""A tiny random Qwen3.5 model, a character-level stub tokenizer and synthetic questions, so that every code path
(hooks, training groups, evaluation, analysis) can run on a CPU in seconds. Used by the tests and by the scripts'
--dry-run option. A random model never answers correctly, so fake_rewards() swaps in a deterministic pseudo-random
scorer when a test needs non-trivial rewards."""
import contextlib
import importlib
import zlib

import numpy as np
import torch

from .data import build_prompt_ids

CHARS = "??0123456789 #.\n=abcxyz+-*/$()klmnopqrstuv"[:40]


class StubTokenizer:
    pad_token_id, eos_token_id, pad_token = 0, 1, "<pad>"

    def apply_chat_template(self, msgs, **kw):
        return msgs[0]["content"]

    def __call__(self, text, add_special_tokens=False):
        keep = int(10 + zlib.crc32(text.encode()) % 15)            # prompts of different lengths, to test padding
        return {"input_ids": [2 + (ord(c) % (len(CHARS) - 2)) for c in text[-keep:]]}

    def batch_decode(self, ids, skip_special_tokens=True):
        return ["".join(CHARS[t] for t in row.tolist() if t > 1) for row in ids]


def tiny_qwen(seed=0):
    """Four decoder layers (three linear-attention, one full-attention), hidden size 64."""
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    torch.manual_seed(seed)
    cfg = Qwen3_5TextConfig(
        vocab_size=len(CHARS), hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        max_position_embeddings=512, pad_token_id=0, eos_token_id=1, bos_token_id=None, tie_word_embeddings=True)
    model = Qwen3_5ForCausalLM(cfg).eval()
    model.requires_grad_(False)
    model.generation_config.eos_token_id = 1
    return model


def synthetic_items(tok, n, offset=0, seed=0):
    rng = np.random.default_rng(seed + offset)
    return [dict(question=f"q{i + offset}", answer=str(int(rng.integers(0, 50))),
                 input_ids=build_prompt_ids(tok, f"what is {i + offset} plus {(i * 7) % 13}?")) for i in range(n)]


def tiny_setup(n_train=80, n_val=24, n_test=40, seed=0):
    tok = StubTokenizer()
    model = tiny_qwen(seed)
    return tok, model, synthetic_items(tok, n_train, 0, seed), synthetic_items(tok, n_val, 1000, seed), \
        synthetic_items(tok, n_test, 2000, seed)


def fake_score(completion, gold):
    """Deterministic pseudo-random (correct, has_answer_line, closeness): about 30% correct."""
    h = zlib.crc32((completion + "|" + gold).encode())
    c = (h % 10) < 3
    return c, bool((h >> 4) % 2) or c, ((h >> 8) % 100) / 100


def fake_is_correct(completion, gold):
    return fake_score(completion, gold)[0]


@contextlib.contextmanager
def fake_rewards(modules=("egglab.trainer", "egglab.survey", "egglab.lexicase")):
    """Replaces score / is_correct in the given modules (those that exist) with the pseudo-random versions."""
    saved = []
    for name in modules:
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        for attr, fake in (("score", fake_score), ("is_correct", fake_is_correct)):
            if hasattr(mod, attr):
                saved.append((mod, attr, getattr(mod, attr)))
                setattr(mod, attr, fake)
    try:
        yield
    finally:
        for mod, attr, orig in saved:
            setattr(mod, attr, orig)
