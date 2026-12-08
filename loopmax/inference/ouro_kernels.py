"""Fused Ouro RMS normalization with the native intermediate rounding points."""
import torch
import triton
import triton.language as tl


@triton.jit
def _norm_kernel(X, W, RESIDUAL, NEXT_WEIGHT, OUT, NEXT,
                 WIDTH: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
                 NEXT_EPS: tl.constexpr, ADD: tl.constexpr, CHAIN: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < WIDTH
    index = row * WIDTH + col
    x = tl.load(X + index, mask=valid, other=0.).to(tl.float32)
    w = tl.load(W + col, mask=valid, other=0.).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x*x, axis=0) / WIDTH + EPS)
    # Ouro casts standardized values *before* multiplying the BF16 weight.
    # The low-precision product is rounded again before the residual addition.
    dtype = X.dtype.element_ty
    result = ((x * inv).to(dtype).to(tl.float32) * w).to(dtype)
    if ADD:
        skip = tl.load(RESIDUAL + index, mask=valid, other=0.).to(tl.float32)
        result = (result.to(tl.float32) + skip).to(dtype)
    tl.store(OUT + index, result, mask=valid)
    if CHAIN:
        x2 = result.to(tl.float32)
        inv2 = tl.rsqrt(tl.sum(x2*x2, axis=0) / WIDTH + NEXT_EPS)
        w2 = tl.load(NEXT_WEIGHT + col, mask=valid, other=0.).to(tl.float32)
        normalized = (x2 * inv2).to(dtype).to(tl.float32) * w2
        tl.store(NEXT + index, normalized, mask=valid)


def norm_update(hidden, norm, residual=None, next_norm=None):
    """Return Ouro RMSNorm, optionally followed by residual addition and a second norm."""
    x = hidden.contiguous()
    width = x.shape[-1]
    if (not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or norm.weight.dtype != x.dtype or norm.weight.shape != (width,)):
        raise ValueError("Eager Ouro normalization requires matching CUDA floating-point inputs and weights")
    if residual is not None and (residual.shape != x.shape or residual.dtype != x.dtype):
        raise ValueError("Residual must have the normalized tensor's shape and dtype")
    if next_norm is not None and (next_norm.weight.shape != (width,) or next_norm.weight.dtype != x.dtype):
        raise ValueError("The chained norm must have a matching weight")
    result = torch.empty_like(x)
    onward = torch.empty_like(x) if next_norm is not None else result
    _norm_kernel[(x.numel() // width,)](
        x, norm.weight, residual.contiguous() if residual is not None else x,
        next_norm.weight if next_norm is not None else norm.weight, result, onward,
        WIDTH=width, BLOCK=triton.next_power_of_2(width), EPS=norm.variance_epsilon,
        NEXT_EPS=next_norm.variance_epsilon if next_norm is not None else 0.,
        ADD=residual is not None, CHAIN=next_norm is not None, num_warps=4,
        enable_fp_fusion=False)
    return result if next_norm is None else (result, onward)


@triton.jit
def _rotate_and_store(Q, K, V, COS, SIN, QOUT, KOUT, VOUT,
                      QH: tl.constexpr, QT: tl.constexpr, KH: tl.constexpr, KT: tl.constexpr,
                      VH: tl.constexpr, VT: tl.constexpr, KOH: tl.constexpr, KOT: tl.constexpr,
                      VOH: tl.constexpr, VOT: tl.constexpr, QHEADS: tl.constexpr,
                      KHEADS: tl.constexpr, WIDTH: tl.constexpr, WRITE_V: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)
    dim = tl.arange(0, WIDTH)
    partner = (dim + WIDTH // 2) % WIDTH
    sign = tl.where(dim < WIDTH // 2, -1., 1.)
    cos = tl.load(COS + row * WIDTH + dim).to(tl.float32)
    sin = tl.load(SIN + row * WIDTH + dim).to(tl.float32)
    dtype = Q.dtype.element_ty
    q = Q + head * QH + row * QT
    main = (tl.load(q + dim).to(tl.float32) * cos).to(dtype).to(tl.float32)
    cross = (tl.load(q + partner).to(tl.float32) * sign * sin).to(dtype).to(tl.float32)
    tl.store(QOUT + (row * QHEADS + head) * WIDTH + dim, main + cross)
    if head < KHEADS:
        k = K + head * KH + row * KT
        main = (tl.load(k + dim).to(tl.float32) * cos).to(dtype).to(tl.float32)
        cross = (tl.load(k + partner).to(tl.float32) * sign * sin).to(dtype).to(tl.float32)
        tl.store(KOUT + head * KOH + row * KOT + dim, main + cross)
        if WRITE_V:
            value = tl.load(V + head * VH + row * VT + dim)
            tl.store(VOUT + head * VOH + row * VOT + dim, value)


def rotate_qk(query, key, rotary, *, value=None, key_out=None, value_out=None):
    _, heads, rows, width = query.shape
    kv_heads = key.shape[1]
    cos, sin = rotary
    if (query.shape[0] != 1 or key.shape != (1, kv_heads, rows, width) or kv_heads > heads
            or width < 2 or width != triton.next_power_of_2(width)
            or cos.shape != (1, rows, width) or sin.shape != cos.shape
            or cos.stride(-2) != width or sin.stride(-2) != width
            or any(t.stride(-1) != 1 or t.dtype != query.dtype for t in (query,key,cos,sin))):
        raise ValueError('Eager RoPE expects unpadded aligned Ouro Q/K and rotary rows')
    q_out = torch.empty((1, rows, heads, width), device=query.device, dtype=query.dtype).transpose(1, 2)
    write_v = value is not None
    if write_v:
        if (key_out.shape != key.shape or value_out.shape != key.shape or value.shape != key.shape
                or any(t.stride(-1) != 1 or t.dtype != query.dtype for t in (value, key_out, value_out))):
            raise ValueError('Eager RoPE requires a writable KV suffix aligned to each key row')
    else:
        key_out = torch.empty((1, rows, kv_heads, width), device=key.device,
                              dtype=key.dtype).transpose(1, 2)
        value = key
        value_out = key_out
    _rotate_and_store[(rows, heads)](
        query, key, value, cos, sin, q_out, key_out, value_out,
        QH=query.stride(1), QT=query.stride(2), KH=key.stride(1), KT=key.stride(2),
        VH=value.stride(1), VT=value.stride(2), KOH=key_out.stride(1), KOT=key_out.stride(2),
        VOH=value_out.stride(1), VOT=value_out.stride(2), QHEADS=heads, KHEADS=kv_heads,
        WIDTH=width, WRITE_V=write_v, num_warps=1, enable_fp_fusion=False)
    return q_out, key_out
