"""Distillation of final-loop probabilities into the attention adapter."""
from __future__ import annotations

import torch
from torch import nn

from .objective import chunked_projected_ce_l1


@torch.no_grad()
def aligned_teacher_hidden(batch: dict, teacher_loop: int) -> torch.Tensor:
    """Align causal teacher row t-1 with draft predictions of token t.

    Only supervised candidate positions are indexed. Tail masks, anchor slots,
    and padded blocks receive a harmless zero hidden rather than indexing past
    the dialogue or into a neighboring sample.
    """
    memory = batch["memory"]
    if memory.loop != teacher_loop or memory.final_hidden is None:
        raise ValueError(f"Target L1 requires R{teacher_loop} teacher memory with final_hidden")
    teacher = memory.final_hidden.detach()
    positions, labels = batch["positions"], batch["labels"]
    unbatched = labels.ndim == 2
    if unbatched:
        positions, labels = positions.unsqueeze(0), labels.unsqueeze(0)
    if (labels.ndim != 3 or positions.shape != labels.shape or teacher.ndim != 3
            or teacher.shape[0] != labels.shape[0]
            or teacher.shape[1] != memory.sequence_length):
        raise ValueError("Teacher hidden and draft positions must have matching dialogue dimensions")
    valid = labels.ne(-100)
    valid[..., 0] = False
    lengths = memory.sequence_lengths
    if lengths is None:
        lengths = positions.new_full((teacher.shape[0],), memory.sequence_length)
    if torch.any(valid & ((positions < 1) | (positions >= lengths[:, None, None]))):
        raise ValueError("Supervised draft positions are outside the teacher dialogue")
    indices = (positions - 1).masked_fill(~valid, 0)
    batch_indices = torch.arange(teacher.shape[0], device=teacher.device)[:, None, None]
    aligned = teacher[batch_indices, indices]
    aligned = aligned.masked_fill(~valid[..., None], 0)
    return aligned.squeeze(0) if unbatched else aligned


class DraftLoss(nn.Module):
    """Register the trainable drafter while keeping its frozen target external."""

    def __init__(self, drafter, *, gamma=7.0, dtype="bfloat16", block_size=16,
                 objective_chunk_blocks=128, objective_checkpointing=True,
                 fused_logits_loss=True, ce_loss_weight=1.0, target_l1_weight=0.0,
                 teacher_loop=4):
        super().__init__()
        self.drafter = drafter
        self.gamma = gamma
        self.dtype = dtype
        self.block_size = block_size
        self.objective_chunk_blocks = objective_chunk_blocks
        self.objective_checkpointing = objective_checkpointing
        self.fused_logits_loss = fused_logits_loss
        self.ce_loss_weight = ce_loss_weight
        self.target_l1_weight = target_l1_weight
        self.teacher_loop = teacher_loop

    def forward(self, batch: dict):
        device = next(self.parameters()).device
        t = batch
        teacher_hidden = aligned_teacher_hidden(batch, self.teacher_loop) if self.target_l1_weight > 0 else None
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=self.dtype == "bfloat16"):
            hidden = self.drafter(
                t["input_ids"], t["positions"], batch["memory"], t["anchors"]
            )
            # True dialogue batches keep separate attention batch dimensions;
            # the additive objective reduces their blocks together.
            labels = t["labels"]
            if hidden.ndim == 4:
                hidden = hidden.flatten(0, 1)
                labels = labels.flatten(0, 1)
                if teacher_hidden is not None:
                    teacher_hidden = teacher_hidden.flatten(0, 1)
            return chunked_projected_ce_l1(
                hidden, labels, self.drafter.project, self.gamma,
                teacher_hidden=teacher_hidden, ce_loss_weight=self.ce_loss_weight,
                target_l1_weight=self.target_l1_weight,
                chunk_blocks=self.objective_chunk_blocks,
                checkpoint=self.objective_checkpointing,
                fused_logits_loss=self.fused_logits_loss,
            )
