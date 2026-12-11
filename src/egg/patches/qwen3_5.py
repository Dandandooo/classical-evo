import torch
from transformers.models.qwen3_5 import modeling_qwen3_5


# The reference decode kernel allocates four [batch, heads, 128, 128] fp32 temporaries (268MB at batch 128) per layer
# per token. Same math, but updating the cached state in place with matmuls.
def recurrent_gated_delta_rule(query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **_):
    dtype = query.dtype
    # Newer transformers pass q/k with fewer heads than v (grouped value attention) and expand them inside this
    # function; do the same, exactly as the reference torch_recurrent_gated_delta_rule. No-op when heads match.
    if key.shape[2] != value.shape[2]:
        query = query.repeat_interleave(value.shape[2] // key.shape[2], dim=2)
        key = key.repeat_interleave(value.shape[2] // key.shape[2], dim=2)
    q, k, v, beta, g = [x.transpose(1, 2).float() for x in (query, key, value, beta, g)]
    if use_qk_l2norm_in_kernel:
        q, k = modeling_qwen3_5.l2norm(q, dim=-1, eps=1e-6), modeling_qwen3_5.l2norm(k, dim=-1, eps=1e-6)
    q = q / q.shape[-1] ** 0.5
    b, h, t, dk = k.shape
    S = torch.zeros(b, h, dk, v.shape[-1], device=v.device) if initial_state is None else initial_state.float().contiguous()
    out = torch.empty_like(v)
    for i in range(t):
        S.mul_(g[:, :, i, None, None].exp())
        delta = (v[:, :, i] - (k[:, :, i, None] @ S).squeeze(-2)) * beta[:, :, i, None]
        S.view(b * h, dk, -1).baddbmm_(k[:, :, i].reshape(b * h, dk, 1), delta.reshape(b * h, 1, -1))
        out[:, :, i] = (q[:, :, i, None] @ S).squeeze(-2)
    return out.transpose(1, 2).contiguous().to(dtype), S if output_final_state else None


def apply():
    modeling_qwen3_5.torch_recurrent_gated_delta_rule = recurrent_gated_delta_rule
