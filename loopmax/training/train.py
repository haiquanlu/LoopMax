"""Train final-loop attention adapters with PyTorch."""
from __future__ import annotations

from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from .backend import TrainingBackend
from .checkpoint import (load_checkpoint, save_checkpoint, source_fingerprint,
                         raise_collective_error, validate_output_directory)
from .data import IndexedTokenDataset
from ..models.huginn import HuginnTeacher, HuginnDrafter
from ..models.ouro import OuroTeacher, OuroDrafter
from ..models.profiles import HUGINN_MODEL, load_model, resolve_snapshot
from .metrics import MetricAccumulator, log_event
from .pipeline import make_token_loader, attach_memory, validate_prepared_manifest
from .strategy import DraftLoss


def rank_world():
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


@torch.no_grad()
def evaluate(loss_module, teacher, dataset, config, device):
    """All ranks perform the same number of wrapped forwards, including the tail.

    FSDP all-gathers are collective even without gradients. Duplicate only the
    last validation batch's missing inputs, and mask every label of those rows.
    """
    rank, world = rank_world()
    metrics = MetricAccumulator(config.block_size, device)
    was_training = loss_module.training
    loss_module.eval()
    limit = min(len(dataset), config.eval_max_samples) if config.eval_max_samples else len(dataset)
    if not limit:
        loss_module.train(was_training)
        return metrics.compute()
    quantum = config.micro_batch_size * world
    padded_count = ((limit + quantum - 1) // quantum) * quantum
    slots = list(range(rank, padded_count, world))
    indices = [index if index < limit else 0 for index in slots]
    loader = make_token_loader(dataset, indices, config, evaluation=True)
    offset = 0
    try:
        for batch in loader:
            count = len(batch["sample_indices"])
            valid = torch.tensor([slot < limit for slot in slots[offset:offset + count]])
            batch["labels"][~valid] = -100
            batch = attach_memory(batch, teacher, config.memory_loop, device,
                                  return_hidden=config.target_l1_weight > 0)
            metrics.update(loss_module(batch))
            offset += count
            del batch
        return metrics.compute()
    finally:
        loss_module.train(was_training)


def fit(config, base, train_data, val_data, *, output_dir, contract_extra=None,
        resume=None, max_steps=None):
    """Drop the incomplete global optimizer window at the end of the epoch."""
    def emit(kind, **values):
        log_event(output_dir, kind, **values)

    rank, world = rank_world()
    device = next(base.parameters()).device
    if len(train_data) == 0:
        raise ValueError("Training split is empty")
    global_batch = config.micro_batch_size * config.gradient_accumulation_steps * world
    total_steps = len(train_data) // global_batch
    if total_steps == 0:
        raise ValueError("Training requires at least one complete global batch")
    epoch_samples = total_steps * global_batch
    dropped_samples = max(0, len(train_data) - epoch_samples)
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be positive")
    if config.target_model == HUGINN_MODEL:
        teacher = HuginnTeacher(base)
        drafter = HuginnDrafter(base, initial_states=teacher.initial_states, draft_loops=config.draft_loops,
                                checkpoint_layers=config.checkpoint_layers,
                                attention_backend=config.attention_backend)
    else:
        teacher = OuroTeacher(base)
        drafter = OuroDrafter(base, checkpoint_layers=config.checkpoint_layers,
                              attention_backend=config.attention_backend)
    drafter = drafter.to(device=device, dtype=getattr(torch, config.dtype))
    loss_module = DraftLoss(drafter, gamma=config.loss_decay_gamma,
                                ce_loss_weight=config.ce_loss_weight,
                                target_l1_weight=config.target_l1_weight,
                                teacher_loop=config.memory_loop,
                                dtype=config.dtype, block_size=config.block_size,
                                objective_chunk_blocks=config.objective_chunk_blocks,
                                objective_checkpointing=config.objective_checkpointing,
                                fused_logits_loss=config.fused_logits_loss)
    trainable_parameters = sum(p.numel() for p in drafter.parameters() if p.requires_grad)
    backend = TrainingBackend(config, total_steps)
    wrapped = backend.prepare_model(loss_module)
    # Logging intervals/path do not change the objective or schedule.
    semantic_config = config.to_dict()
    for key in ("output_dir", "data_dir", "target_path", "save_interval", "max_checkpoints",
                "eval_interval", "log_interval", "eval_at_end", "save_at_end",
                "dataloader_num_workers", "dataloader_pin_memory"):
        semantic_config.pop(key)
    contract = {
        "config": semantic_config, "world_size": world, "global_batch": global_batch,
        "total_steps": total_steps, "train_size": len(train_data),
        "epoch_samples": epoch_samples,
        "tail_policy": "drop_incomplete_global_optimizer_window",
        "precision_optimizer": "adamw_fp32_masters_v1",
        "batching": "padded_dialogues_v1",
        "source": source_fingerprint(),
        "mask_embedding": "frozen_target_lookup", "label_alignment": "same_position",
        "memory_prefix": "position < anchor", **(contract_extra or {}),
    }
    output_dir = Path(output_dir)
    step, cursor = 0, 0
    if resume:
        step, cursor = load_checkpoint(resume, drafter=drafter, backend=backend, contract=contract)
        if cursor != step * global_batch or not 0 <= step <= total_steps:
            raise ValueError("Checkpoint cursor is not an optimizer-window boundary")
    # A rejected resume must not overwrite the previous run's metadata or replay
    # into a directory containing newer checkpoints.
    validate_output_directory(output_dir, resume=resume, step=step, contract=contract)
    error = None
    if rank == 0:
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "config.json").write_text(json.dumps(config.to_dict(), indent=2) + "\n")
            (output_dir / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
        except Exception as exc:
            error = exc
    raise_collective_error(error, "Run metadata initialization")
    generator = torch.Generator().manual_seed(config.seed)
    order = torch.randperm(len(train_data), generator=generator)[:epoch_samples].tolist()
    emit("start", step=step, cursor=cursor, train_samples=len(train_data),
              validation_samples=len(val_data), total_steps=total_steps, global_batch=global_batch,
              epoch_samples=epoch_samples, dropped_samples=dropped_samples,
              trainable_parameters=trainable_parameters,
              sharding_strategy=config.sharding_strategy, backend_wrapper=backend.wrapper,
              micro_batch_size=config.micro_batch_size,
              memory_loop=config.memory_loop,
              drafter_architecture=config.drafter_architecture,
              draft_loops=config.draft_loops if config.drafter_architecture == "huginn_attention" else None,
              anchors_per_sequence=config.num_anchors)
    saved_step = step if resume else None
    local_indices = order[cursor:][rank::world]
    loader = make_token_loader(train_data, local_indices, config)
    iterator = iter(loader)
    while cursor < len(order) and (max_steps is None or step < max_steps):
        start_time = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        metrics = MetricAccumulator(config.block_size, device)
        wait_seconds = 0.0
        input_tokens = anchor_count = longest_sequence = 0
        for micro in range(config.gradient_accumulation_steps):
            fetch_time = time.perf_counter()
            batch = next(iterator)
            wait_seconds += time.perf_counter() - fetch_time
            if len(batch["sample_indices"]) != config.micro_batch_size:
                raise RuntimeError("Incomplete microbatch in a full optimizer window")
            lengths = batch["sequence_lengths"]
            input_tokens += int(lengths.sum())
            anchor_count += int(batch["block_keep_mask"].sum())
            longest_sequence = max(longest_sequence, int(lengths.max()))
            batch = attach_memory(batch, teacher, config.memory_loop, device,
                                  return_hidden=config.target_l1_weight > 0)
            with backend.sync_context(micro + 1 == config.gradient_accumulation_steps):
                terms = wrapped(batch)
                (terms[0] / config.gradient_accumulation_steps).backward()
            metrics.update(terms)
            del batch, terms
        grad_norm = backend.step(metrics.values[1].float(), config.gradient_accumulation_steps)
        cursor += global_batch
        step += 1
        if step % config.log_interval == 0 or cursor == len(order):
            work = torch.tensor([input_tokens, anchor_count], device=device)
            longest = torch.tensor(longest_sequence, device=device)
            if dist.is_initialized():
                dist.all_reduce(work)
                dist.all_reduce(longest, op=dist.ReduceOp.MAX)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start_time
            metrics = metrics.compute()
            emit("train", step=step, cursor=cursor, **metrics,
                      seconds=elapsed, samples_per_second=global_batch / elapsed,
                      supervised_tokens_per_second=metrics["supervised_tokens"] / elapsed,
                      lr=backend.learning_rate,
                      input_tokens=int(work[0]), anchors=int(work[1]), longest_sequence=int(longest),
                      data_wait_seconds=wait_seconds, grad_norm=float(grad_norm),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0)
        if config.eval_interval and step % config.eval_interval == 0 and len(val_data):
            emit("validation", step=step,
                      **evaluate(wrapped, teacher, val_data, config, device))
        if config.save_interval and step % config.save_interval == 0:
            save_checkpoint(output_dir, drafter=drafter, backend=backend,
                            contract=contract, step=step, cursor=cursor,
                            max_checkpoints=config.max_checkpoints)
            saved_step = step
    if config.save_at_end and step and saved_step != step:
        save_checkpoint(output_dir, drafter=drafter, backend=backend,
                        contract=contract, step=step, cursor=cursor,
                        max_checkpoints=config.max_checkpoints)
    if config.eval_at_end and len(val_data) and (step > 0) and not (config.eval_interval and step % config.eval_interval == 0):
        emit("validation", step=step,
                  **evaluate(wrapped, teacher, val_data, config, device))
    emit("finish", step=step, cursor=cursor,
              epoch_complete=cursor == epoch_samples, total_steps=total_steps,
              epoch_samples=epoch_samples, dropped_samples=dropped_samples)
    return {"step": step, "cursor": cursor, "total_steps": total_steps,
            "epoch_samples": epoch_samples, "dropped_samples": dropped_samples, "drafter": drafter,
            "backend": backend, "contract": contract}


def run(config, *, resume=None, max_steps=None):
    from ..checkpoints import resolve_checkpoint

    config.validate(require_paths=True)
    if resume is not None:
        resume = resolve_checkpoint(resume)
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA device")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if "RANK" in os.environ:
        dist.init_process_group("nccl", device_id=device)
    try:
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        train_data = IndexedTokenDataset(Path(config.data_dir).resolve(), split="train")
        val_data = IndexedTokenDataset(Path(config.data_dir).resolve(), split="validation")
        validate_prepared_manifest(config, train_data)
        path = resolve_snapshot(config.profile, config.target_path)
        base = load_model(config.profile, path, device=device, dtype=getattr(torch, config.dtype))
        fit(config, base, train_data, val_data, output_dir=config.output_dir,
            resume=resume, max_steps=max_steps,
            contract_extra={"data_fingerprint": train_data.fingerprint,
                            "libraries": {name: version(name) for name in ("torch", "transformers")}})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
