"""Right-aligned FA3 over contiguous target KV for unusually wide verification windows."""

from functools import partial


def _attend(start, rows, attention, q, k_cache, v_cache):
    from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache

    # The attention module wrote these slots before entering the dense callback. Preserve
    # the pool's physical row stride (which can include alignment padding).
    kv_heads, dim = attention.num_kv_heads, attention.head_dim
    keys = k_cache.narrow(0, start, rows).view(1, rows, kv_heads, dim)
    values = v_cache.narrow(0, start, rows).view(1, rows, kv_heads, dim)
    queries = q.reshape(1, -1, attention.num_heads, dim)
    result = flash_attn_with_kvcache(queries, keys, values, causal=True,
                                    softmax_scale=attention.scaling, ver=3)
    return result.reshape(q.shape[0], attention.q_size)


def wide_suffix_attention(target, prefix, width):
    """Dense attention for a single request whose KV slots are contiguous, or None."""
    if width <= 64 or not target._contiguous or not target.model.wide_attention:
        return None
    return partial(_attend, target._slot_start, prefix + width)
