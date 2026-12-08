"""Single-request attention over a contiguous prefix and a newly appended block."""
import torch
from torch.nn import functional as F


def attend(query, key, value, *, causal, scale=None):
    """Causal queries occupy the last Q positions in K. Draft blocks see all keys."""
    if query.is_cuda:
        return torch.ops.aten._scaled_dot_product_flash_attention(
            query, key, value, 0.0, is_causal=causal, return_debug_mask=False, scale=scale,
        )[0]
    mask = None
    if causal:
        width, end = query.size(2), key.size(2)
        positions = torch.arange(end - width, end, device=query.device)
        mask = torch.arange(end, device=query.device) <= positions[:, None]
    return F.scaled_dot_product_attention(query, key, value, attn_mask=mask, scale=scale,
                                          enable_gqa=query.size(1) != key.size(1))
