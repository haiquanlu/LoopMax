"""Training recipe and checkpoint contract for LoopMax attention adapters."""
from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path

import yaml

from ..models.profiles import PROFILES, HUGINN_MODEL


@dataclass(frozen=True)
class TrainingConfig:
    target_model: str = "ByteDance/Ouro-2.6B"
    target_path: str | None = None
    data_dir: str | None = None
    output_dir: str | None = None
    draft_loops: int = 1
    mask_token_id: int = 0
    block_size: int = 16
    max_seq_length: int = 4096
    num_anchors: int = 512
    objective_chunk_blocks: int = 128
    objective_checkpointing: bool = False
    fused_logits_loss: bool = True
    checkpoint_layers: bool = False
    attention_backend: str = "flex"
    sharding_strategy: str = "NO_SHARD"
    dataloader_num_workers: int = 2
    dataloader_pin_memory: bool = True
    dtype: str = "bfloat16"
    learning_rate: float = 1e-4
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-8
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    grad_clip: float = 1.0
    loss_decay_gamma: float = 7.0
    ce_loss_weight: float = 0.1
    target_l1_weight: float = 0.9
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    num_train_epochs: int = 1
    seed: int = 42
    save_interval: int = 100
    max_checkpoints: int = 2
    eval_interval: int = 100
    eval_max_samples: int = 128
    log_interval: int = 1
    eval_at_end: bool = True
    save_at_end: bool = True

    @property
    def profile(self):
        return PROFILES[self.target_model]

    @property
    def target_revision(self):
        return self.profile.revision

    @property
    def memory_loop(self):
        return self.profile.full_depth

    @property
    def drafter_architecture(self):
        return self.profile.architecture

    def validate(self, *, require_paths=False):
        if self.target_model not in PROFILES:
            raise ValueError(f"Unknown target model: {self.target_model}")
        if require_paths:
            missing = [name for name in ("data_dir", "output_dir") if getattr(self, name) is None]
            if missing:
                flags = " and ".join("--" + name.replace("_", "-") for name in missing)
                raise ValueError(f"Set {flags} or the corresponding training YAML fields")
        for key, value in asdict(self).items():
            default = getattr(type(self), key)
            if type(default) in (bool, int) and type(value) is not type(default):
                raise ValueError(f"Invalid type for {key}")
            if type(default) is float and (type(value) not in (float, int) or not math.isfinite(value)):
                raise ValueError(f"{key} must be a finite number")
        if self.block_size != 16 or self.mask_token_id != 0 or self.num_train_epochs != 1:
            raise ValueError("LoopMax trains one epoch with one anchor and 15 mask tokens (ID 0)")
        if self.draft_loops not in ((1, 2, 4, 8) if self.target_model == HUGINN_MODEL else (1,)):
            raise ValueError("Unsupported drafter recurrence count")
        if self.max_seq_length < 2 or (self.target_model == HUGINN_MODEL and self.max_seq_length > 4096):
            raise ValueError("Invalid training sequence length")
        if min(self.num_anchors, self.micro_batch_size, self.gradient_accumulation_steps, self.log_interval) < 1:
            raise ValueError("Anchor, batch, accumulation and logging counts must be positive")
        if min(self.dataloader_num_workers, self.eval_interval, self.eval_max_samples, self.save_interval,
               self.max_checkpoints, self.objective_chunk_blocks, self.seed) < 0:
            raise ValueError("Training counts and seed must be nonnegative")
        if self.sharding_strategy not in ("NO_SHARD", "SHARD_GRAD_OP", "FULL_SHARD"):
            raise ValueError("Unsupported sharding strategy")
        if self.attention_backend not in ("sdpa", "flex") or self.dtype not in ("float32", "bfloat16"):
            raise ValueError("Unsupported attention backend or dtype")
        if min(self.ce_loss_weight, self.target_l1_weight) < 0 or self.ce_loss_weight + self.target_l1_weight == 0:
            raise ValueError("Loss weights must be nonnegative with a positive sum")
        if (min(self.adam_eps, self.learning_rate, self.grad_clip, self.loss_decay_gamma) <= 0
                or not 0 <= self.warmup_ratio < 1 or self.weight_decay < 0):
            raise ValueError("Invalid optimizer or loss-decay settings")
        if (not isinstance(self.adam_betas, (tuple, list)) or len(self.adam_betas) != 2
                or any(type(b) not in (float, int) or not 0 <= b < 1 for b in self.adam_betas)):
            raise ValueError("AdamW requires two beta values in [0, 1)")

    def to_dict(self):
        data = json.loads(json.dumps(asdict(self)))
        data.update(target_revision=self.target_revision, memory_loop=self.memory_loop,
                    drafter_architecture=self.drafter_architecture, target_num_loops=self.memory_loop,
                    draft_num_hidden_layers=self.profile.layers)
        if self.target_model == HUGINN_MODEL:
            data["feature_capture"] = "huginn_native_r32_kv"
        return data


def load_config(path=None, overrides=None, *, require_paths=False):
    values = {} if path is None else yaml.safe_load(Path(path).expanduser().read_text())
    if not isinstance(values, dict):
        raise ValueError("Expected a YAML mapping of training parameters")
    values.update(overrides or {})
    unknown = set(values) - {field.name for field in fields(TrainingConfig)}
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    for key in ("data_dir", "output_dir", "target_path"):
        value = values.get(key)
        if value is not None:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a nonempty path")
            values[key] = str(Path(value).expanduser())
    config = TrainingConfig(**values)
    config.validate(require_paths=require_paths)
    return config


def add_data_options(parser):
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--config", help="Use the target and data settings from a training YAML")
    target.add_argument("--model", choices=PROFILES, help="Select a target directly")
    parser.add_argument("--model-path", dest="target_path", help="Local copy of the pinned model snapshot")
    parser.add_argument("--seed", type=int, help="Override the recipe seed (default 42)")


def data_config(args):
    overrides = {key: value for key, value in (
        ("target_model", args.model), ("target_path", args.target_path),
        ("seed", args.seed), ("max_seq_length", getattr(args, "max_seq_length", None)),
    ) if value is not None}
    return load_config(args.config, overrides)
