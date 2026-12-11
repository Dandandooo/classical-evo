"""Batched greedy decoding."""
import torch
from transformers import GenerationConfig


def _eos_ids(model, tok):
    eos = model.generation_config.eos_token_id or tok.eos_token_id
    if eos is None:
        return []
    return list(eos) if isinstance(eos, (list, tuple)) else [eos]


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens, min_new_tokens=0):
    """Left-pads token-id lists and greedy-decodes them in one batch (row order preserved).

    Returns (texts, n_tokens, finished): finished[i] is False when row i hit max_new_tokens without EOS.
    min_new_tokens > 0 forces every row to run that long (used only for timing and memory benchmarks)."""
    L = max(map(len, prompts))
    ids = torch.full((len(prompts), L), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, p in enumerate(prompts):
        ids[i, L - len(p):] = torch.tensor(p)
        mask[i, L - len(p):] = 1
    eos = _eos_ids(model, tok)
    cfg = GenerationConfig(max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens or None, do_sample=False,
                           pad_token_id=tok.pad_token_id, eos_token_id=eos or None)
    out = model.generate(input_ids=ids.to(model.device), attention_mask=mask.to(model.device), generation_config=cfg)
    gen = out[:, L:]
    if eos and gen.shape[1]:
        is_eos = torch.isin(gen, torch.tensor(eos, device=gen.device))
        finished = is_eos.any(1)
        n_tok = torch.where(finished, is_eos.int().argmax(1), torch.full_like(finished, gen.shape[1], dtype=torch.long))
    else:
        finished = torch.zeros(gen.shape[0], dtype=torch.bool)
        n_tok = torch.full((gen.shape[0],), gen.shape[1])
    return tok.batch_decode(gen, skip_special_tokens=True), n_tok.cpu().numpy(), finished.cpu().numpy()
