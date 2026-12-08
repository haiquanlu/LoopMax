"""Small additive diagnostics; no speculative acceptance claims."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.distributed as dist


class MetricAccumulator:
    loss_names = ("ce_loss", "target_l1_loss")

    def __init__(self, block_size=16, device="cpu"):
        self.position_offset = 2 + 2 * len(self.loss_names)
        self.values = torch.zeros(self.position_offset + 2 * (block_size - 1),
                                  dtype=torch.float64, device=device)
        self.width = block_size - 1

    def update(self, output):
        numerator, denominator, correct, counts, ce, l1 = output
        terms = [numerator, denominator, ce, denominator, l1, denominator]
        self.values += torch.cat((*[term.detach().reshape(1) for term in terms],
                                  correct.detach(), counts.detach())).to(self.values)

    def compute(self):
        values = self.values.clone()
        if dist.is_initialized():
            dist.all_reduce(values)
        values = values.cpu()
        correct = values[self.position_offset:self.position_offset + self.width]
        counts = values[self.position_offset + self.width:]
        metrics = {"loss": float(values[0] / values[1]) if values[1] else None,
                   "label_accuracy": float(correct.sum() / counts.sum()) if counts.sum() else None,
                   "position_accuracy": [float(c / n) if n else None for c, n in zip(correct, counts)],
                   "supervised_tokens": int(counts.sum()), "loss_weight": float(values[1])}
        for index, name in enumerate(self.loss_names):
            numerator, denominator = values[2 + 2 * index:4 + 2 * index]
            metrics[name] = float(numerator / denominator) if denominator else None
        return metrics


def log_event(output_dir, kind: str, **values):
    if dist.is_initialized() and dist.get_rank() != 0:
        return
    event = {"event": kind, "time": time.time(), **values}
    line = json.dumps(event, ensure_ascii=False, allow_nan=False)
    print(line, flush=True)
    with (Path(output_dir) / "metrics.jsonl").open("a") as handle:
        handle.write(line + "\n")
