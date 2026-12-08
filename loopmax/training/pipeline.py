"""Batch token records, preserving dialogue boundaries and absolute anchor positions."""
from __future__ import annotations

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from ..models.profiles import HUGINN_MODEL
from .data import (ASSISTANT_SPAN_POLICY, HUGINN_SPAN_POLICY, RAW_IDS_POLICY,
                   blocks_from_record)

def record_features(record, config, index, *, evaluation=False):
    seed = (config.seed + 1000003 * index + (104729 if evaluation else 0)) % (2**63 - 1)
    blocks = blocks_from_record(
        record, num_anchors=config.num_anchors, block_size=config.block_size,
        mask_token_id=config.mask_token_id, generator=torch.Generator().manual_seed(seed),
    )
    if not len(blocks):
        raise ValueError(f"Record has no valid anchors: {record.id}")
    return {
        "teacher_input_ids": torch.tensor(record.input_ids, dtype=torch.long),
        "input_ids": blocks.input_ids, "positions": blocks.positions,
        "labels": blocks.labels, "anchors": blocks.anchors,
        "sample_indices": torch.tensor(index, dtype=torch.long),
    }


def collate_features(samples):
    """Pad dialogues and anchor counts independently; preserve local positions."""
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    lengths = torch.tensor([s["teacher_input_ids"].numel() for s in samples])
    max_seq, max_blocks = int(lengths.max()), max(s["anchors"].numel() for s in samples)
    width = samples[0]["input_ids"].shape[-1]
    result = {
        "teacher_input_ids": torch.stack([F.pad(s["teacher_input_ids"], (0, max_seq - len(s["teacher_input_ids"]))) for s in samples]),
        "sequence_lengths": lengths,
        "sample_indices": torch.stack([s["sample_indices"] for s in samples]),
    }
    for name in ("input_ids", "positions", "labels"):
        values = []
        for sample in samples:
            value = sample[name]
            if value.shape != (sample["anchors"].numel(), width):
                raise ValueError(f"Invalid {name} block shape")
            padding = max_blocks - value.shape[0]
            if name == "positions":
                padded = torch.arange(width).expand(padding, -1)
            else:
                padded = value.new_full((padding, width), -100 if name == "labels" else 0)
            values.append(torch.cat((value, padded)))
        result[name] = torch.stack(values)
    result["anchors"] = torch.stack([F.pad(s["anchors"], (0, max_blocks - len(s["anchors"])), value=-1) for s in samples])
    result["block_keep_mask"] = result["anchors"] >= 0
    return result


class TokenFeatures(Dataset):
    def __init__(self, dataset, indices, config, evaluation):
        self.dataset, self.indices = dataset, indices
        self.config, self.evaluation = config, evaluation

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = self.indices[position]
        return record_features(self.dataset[index], self.config, index, evaluation=self.evaluation)


def make_token_loader(dataset, indices, config, *, evaluation=False):
    workers = config.dataloader_num_workers
    return DataLoader(
        TokenFeatures(dataset, indices, config, evaluation), batch_size=config.micro_batch_size,
        collate_fn=collate_features, num_workers=workers,
        multiprocessing_context="spawn" if workers else None,
        pin_memory=config.dataloader_pin_memory and torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(config.seed), drop_last=True,
    )


def attach_memory(batch, teacher, memory_loop, device, *, return_hidden=False):
    batch = {name: value.to(device, non_blocking=True) for name, value in batch.items()}
    batch["memory"] = teacher.extract(batch["teacher_input_ids"], memory_loop, return_hidden=return_hidden,
                                      sequence_lengths=batch["sequence_lengths"])
    return batch


def validate_prepared_manifest(config, dataset):
    huginn = config.target_model == HUGINN_MODEL
    expected = {
        ("tokenizer", "revision"): config.target_revision,
        ("tokenizer", "vocab_size"): config.profile.vocab_size,
        ("preprocessing", "max_seq_length"): config.max_seq_length,
        ("preprocessing", "truncation_side"): "right",
        ("preprocessing", "raw_ids_policy"): RAW_IDS_POLICY,
        ("preprocessing", "assistant_span_policy"): HUGINN_SPAN_POLICY if huginn else ASSISTANT_SPAN_POLICY,
    }
    for (section, field), value in expected.items():
        stored = dataset.manifest.get(section, {}).get(field)
        # Older Ouro token databases used the implementation name for the same span boundaries.
        if not huginn and field == "assistant_span_policy" and stored == "specforge_general_parser_all_turns_v1":
            continue
        if stored != value:
            raise ValueError(f"Prepared token manifest mismatch: {section}.{field}")
