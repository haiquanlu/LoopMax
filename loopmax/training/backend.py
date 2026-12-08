"""Distributed attention-adapter updates with FP32 AdamW master weights."""
from contextlib import nullcontext
from functools import partial
import math

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


class TrainingBackend:
    def __init__(self, config, total_steps):
        self.config, self.total_steps = config, total_steps
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.wrapper = "none"

    def prepare_model(self, model):
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

        self.drafter = model.drafter
        dtype = getattr(torch, self.config.dtype)
        if not all(p.dtype == dtype for p in self.drafter.parameters()):
            raise ValueError("Trainable parameters must match the requested dtype")
        device = next(model.parameters()).device
        if self.world > 1 and self.config.sharding_strategy == "NO_SHARD":
            model = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                                            broadcast_buffers=False, gradient_as_bucket_view=True)
            self.wrapper = "ddp"
        elif self.world > 1:
            if device.type != "cuda":
                raise ValueError("Sharded training requires CUDA")
            attention_types = {type(m) for m in self.drafter.attentions}
            model = FSDP(model, device_id=device, use_orig_params=True,
                         sharding_strategy=ShardingStrategy[self.config.sharding_strategy],
                         mixed_precision=MixedPrecision(param_dtype=dtype, buffer_dtype=torch.float32),
                         auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls=attention_types))
            self.wrapper = "fsdp"
        self.module = model
        self.params = [p for p in self.drafter.parameters() if p.requires_grad]
        self.masters = [torch.nn.Parameter(p.detach().to(torch.float32, copy=True)) for p in self.params]
        self.optimizer = torch.optim.AdamW(self.masters, lr=self.config.learning_rate,
                                           betas=tuple(self.config.adam_betas), eps=self.config.adam_eps,
                                           weight_decay=self.config.weight_decay, fused=device.type == "cuda")
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, self._lr_factor)
        return model

    def _lr_factor(self, completed):
        warmup = int(self.total_steps * self.config.warmup_ratio)
        if completed < warmup:
            return (completed + 1) / warmup
        progress = (completed - warmup) / (self.total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * progress))

    def sync_context(self, final_microbatch):
        if self.world > 1 and not final_microbatch:
            return self.module.no_sync()
        return nullcontext()

    @torch.no_grad()
    def step(self, local_weight, accumulation):
        weight = local_weight.clone()
        if self.world > 1:
            dist.all_reduce(weight)
        if not torch.isfinite(weight) or weight <= 0:
            raise ValueError("The global supervised loss weight must be finite and positive")
        grads = [p.grad for p in self.params if p.grad is not None]
        # DDP/FSDP average across ranks and backward divided by the accumulation count.
        torch._foreach_mul_(grads, self.world * accumulation / weight)
        squares = torch.stack([torch.linalg.vector_norm(g, dtype=torch.float32).square() for g in grads]).sum()
        if self.wrapper == "fsdp":
            dist.all_reduce(squares)
        norm = squares.sqrt()
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite gradient norm")
        clip = (self.config.grad_clip / (norm + 1e-6)).clamp(max=1.0)
        for param, master in zip(self.params, self.masters, strict=True):
            if param.grad is not None:
                master.grad = param.grad.float() * clip
        self.optimizer.step()
        self.scheduler.step()
        for param, master in zip(self.params, self.masters, strict=True):
            param.copy_(master)
        self.module.zero_grad(set_to_none=True)
        self.optimizer.zero_grad(set_to_none=True)
        return norm

    @property
    def learning_rate(self):
        return self.optimizer.param_groups[0]["lr"]

    @property
    def optimizer_state_is_replicated(self):
        return self.wrapper != "fsdp"

    def _model_state(self, *, load=None):
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, FullStateDictConfig, StateDictType

        module = self.module.module if self.wrapper == "ddp" else self.module
        context = nullcontext()
        if self.wrapper == "fsdp":
            cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=load is None)
            context = FSDP.state_dict_type(module, StateDictType.FULL_STATE_DICT, cfg)
        with context:
            if load is not None:
                return module.load_state_dict(load, strict=True)
            return module.state_dict()

    def state_dict(self):
        return {"format_version": 1, "wrapper": self.wrapper, "world_size": self.world,
                "model": self._model_state(), "fp32_params": [p.detach() for p in self.masters],
                "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict()}

    def validate_state_dict(self, state):
        if (state.get("format_version") != 1 or state.get("wrapper") != self.wrapper
                or state.get("world_size") != self.world):
            raise ValueError("Resume requires the original backend and world size")
        masters = state["fp32_params"]
        if len(masters) != len(self.masters) or any(a.shape != b.shape for a, b in zip(masters, self.masters)):
            raise ValueError("Checkpoint FP32 master shards differ from this rank")

    @torch.no_grad()
    def load_state_dict(self, state):
        self.validate_state_dict(state)
        self._model_state(load=state["model"])
        for master, saved in zip(self.masters, state["fp32_params"], strict=True):
            master.copy_(saved)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])

    @staticmethod
    def export_drafter_state(state, drafter):
        weights = state["model"]
        if any(not name.startswith("drafter.") for name in weights):
            raise ValueError("Checkpoint contains parameters outside the drafter")
        return {name.removeprefix("drafter."): tensor for name, tensor in weights.items()}

    @staticmethod
    def import_drafter_state(weights, drafter):
        return {"drafter." + name: value for name, value in weights.items()}
