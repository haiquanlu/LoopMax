"""Additive CE and optional target-distribution L1, normalized per optimizer window."""
from __future__ import annotations

from collections.abc import Callable
import math

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as checkpoint_chunk


def position_weights(block_size: int, gamma: float | None, *, device=None) -> torch.Tensor:
    weights = torch.ones(block_size, dtype=torch.float32, device=device)
    if gamma is not None:
        if gamma <= 0:
            raise ValueError("gamma must be positive")
        weights[1:] = torch.exp(-torch.arange(block_size - 1, device=device) / gamma)
    weights[0] = 0
    return weights


def chunked_projected_ce_l1(
    hidden: torch.Tensor,
    labels: torch.Tensor,
    project: Callable[[torch.Tensor], torch.Tensor],
    gamma: float | None = 7.0,
    *,
    teacher_hidden: torch.Tensor | None = None,
    ce_loss_weight: float = 1.0,
    target_l1_weight: float = 0.0,
    chunk_blocks: int = 128,
    checkpoint: bool = True,
    fused_logits_loss: bool = True,
):
    """Return total numerator, weight, correct/count, and detached CE/L1 numerators.

    ``hidden`` and ``labels`` contain all selected blocks in the microbatch. Slot zero
    remains in the drafter computation but never enters the frozen LM head.
    ``teacher_hidden`` has the same shape, already aligned so draft slot i uses
    the teacher's final normalized hidden at original token position ``a + i - 1``.

    Both implementations compute temperature-one, full-vocabulary
    probability L1 (sum, not mean or TV) with FP32 softmax. Both terms use the
    same mask and position weights. Their absolute coefficients scale the
    numerator, never the denominator; diagnostics retain the unscaled terms.
    The trainer owns normalization across ranks and the accumulation window.
    """
    if hidden.ndim != 3 or labels.ndim != 2 or hidden.shape[:2] != labels.shape:
        raise ValueError("Expected hidden[N,B,H] and labels[N,B]")
    if hidden.size(0) == 0 or chunk_blocks < 0:
        raise ValueError("Expected at least one block and a nonnegative chunk size")
    if labels.shape[1] < 2:
        raise ValueError("The anchor block must contain at least one candidate")
    for name, value in (("ce_loss_weight", ce_loss_weight), ("target_l1_weight", target_l1_weight)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be finite and nonnegative")
    if ce_loss_weight == 0 and target_l1_weight == 0:
        raise ValueError("At least one loss weight must be positive")
    if target_l1_weight > 0:
        if teacher_hidden is None or teacher_hidden.shape != hidden.shape:
            raise ValueError("Target L1 requires aligned teacher_hidden with the draft hidden shape")
        if teacher_hidden.device != hidden.device:
            raise ValueError("Teacher and draft hidden must be on the same device")
    weights = position_weights(labels.shape[1], gamma, device=labels.device)[1:]

    def chunk_terms(chunk_hidden, chunk_labels, chunk_teacher=None):
        logits = project(chunk_hidden)
        valid = chunk_labels.ne(-100)
        safe_labels = chunk_labels.masked_fill(~valid, 0)
        with torch.no_grad():
            teacher_logits = project(chunk_teacher.detach()) if chunk_teacher is not None else None
        if fused_logits_loss and logits.is_cuda:
            from .loss_kernel import FusedTerms

            ce, l1, predictions = FusedTerms.apply(logits, safe_labels, teacher_logits)
        else:
            x = logits.to(torch.promote_types(logits.dtype, torch.float32))
            ce = F.cross_entropy(x.flatten(0, -2), safe_labels.flatten(), reduction="none").view_as(chunk_labels)
            l1 = ((x.float().softmax(-1) - teacher_logits.float().softmax(-1)).abs().sum(-1)
                  if teacher_logits is not None else 0)
            predictions = x.detach().argmax(-1)
        loss_weights = valid * weights
        ce_numerator = (ce * loss_weights).sum()
        l1_numerator = (l1 * loss_weights).sum()
        numerator = ce_loss_weight * ce_numerator + target_l1_weight * l1_numerator
        denominator = loss_weights.sum().detach()
        with torch.no_grad():
            correct = ((predictions == chunk_labels) & valid).sum(0)
            counts = valid.sum(0)
        return numerator, denominator, correct, counts, ce_numerator.detach(), l1_numerator.detach()

    inputs = (hidden[:, 1:], labels[:, 1:])
    if target_l1_weight > 0:
        inputs += (teacher_hidden[:, 1:].detach(),)
    size = chunk_blocks or hidden.size(0)
    totals = None
    for start in range(0, hidden.size(0), size):
        args = tuple(x[start:start + size] for x in inputs)
        terms = (checkpoint_chunk(chunk_terms, *args, use_reentrant=False)
                 if checkpoint and torch.is_grad_enabled() else chunk_terms(*args))
        totals = terms if totals is None else tuple(a + b for a, b in zip(totals, terms, strict=True))
    return totals
