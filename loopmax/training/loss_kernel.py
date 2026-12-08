"""Full-vocabulary cross-entropy and probability L1 in one Triton row per token."""
import torch
import triton
import triton.language as tl


@triton.jit
def _forward(X, Y, T, CE, L1, IDS, LOG_Z, LOG_T, DOT,
             VOCAB: tl.constexpr, WIDTH: tl.constexpr, HAS_TEACHER: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    x = tl.load(X + row * VOCAB + col, col < VOCAB, other=-float("inf")).to(tl.float32)
    xmax = tl.max(x, 0)
    log_z = xmax + tl.log(tl.sum(tl.exp(x - xmax), 0))
    label = tl.load(Y + row)
    tl.store(CE + row, log_z - tl.load(X + row * VOCAB + label).to(tl.float32))
    tl.store(IDS + row, tl.argmax(x, 0))
    tl.store(LOG_Z + row, log_z)
    if HAS_TEACHER:
        t = tl.load(T + row * VOCAB + col, col < VOCAB, other=-float("inf")).to(tl.float32)
        tmax = tl.max(t, 0)
        log_t = tmax + tl.log(tl.sum(tl.exp(t - tmax), 0))
        p = tl.exp(x - log_z)
        diff = p - tl.exp(t - log_t)
        sign = tl.where(diff > 0, 1.0, tl.where(diff < 0, -1.0, 0.0))
        tl.store(L1 + row, tl.sum(tl.abs(diff), 0))
        tl.store(LOG_T + row, log_t)
        tl.store(DOT + row, tl.sum(p * sign, 0))
    else:
        tl.store(L1 + row, 0.0)


@triton.jit
def _backward(X, Y, T, LOG_Z, LOG_T, DOT, DCE, DL1, DX,
              VOCAB: tl.constexpr, WIDTH: tl.constexpr, HAS_TEACHER: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    x = tl.load(X + row * VOCAB + col, col < VOCAB, other=-float("inf")).to(tl.float32)
    p = tl.exp(x - tl.load(LOG_Z + row))
    grad = (p - (col == tl.load(Y + row)).to(tl.float32)) * tl.load(DCE + row)
    if HAS_TEACHER:
        t = tl.load(T + row * VOCAB + col, col < VOCAB, other=-float("inf")).to(tl.float32)
        diff = p - tl.exp(t - tl.load(LOG_T + row))
        sign = tl.where(diff > 0, 1.0, tl.where(diff < 0, -1.0, 0.0))
        grad += tl.load(DL1 + row) * p * (sign - tl.load(DOT + row))
    tl.store(DX + row * VOCAB + col, grad, col < VOCAB)


class FusedTerms(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels, teacher):
        x, y = logits.contiguous(), labels.contiguous()
        t = teacher.contiguous() if teacher is not None else x
        rows, vocab = y.numel(), x.size(-1)
        ce, l1, z, tz, dot = torch.empty((5, *y.shape), device=x.device, dtype=torch.float32).unbind()
        ids = torch.empty_like(y)
        width = triton.next_power_of_2(vocab)
        _forward[(rows,)](x, y, t, ce, l1, ids, z, tz, dot, vocab, width, teacher is not None, num_warps=8)
        ctx.save_for_backward(x, y, t, z, tz, dot)
        ctx.has_teacher = teacher is not None
        ctx.mark_non_differentiable(ids)
        return ce, l1, ids

    @staticmethod
    def backward(ctx, dce, dl1, _ids):
        x, y, t, z, tz, dot = ctx.saved_tensors
        dx = torch.empty_like(x)
        vocab = x.size(-1)
        _backward[(y.numel(),)](x, y, t, z, tz, dot, dce.contiguous(), dl1.contiguous(), dx,
                                vocab, triton.next_power_of_2(vocab), ctx.has_teacher, num_warps=8)
        return dx, None, None
