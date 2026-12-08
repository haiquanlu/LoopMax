"""Load native v2 attention-only exports without touching optimizer state."""
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file

from ..models.huginn import HuginnDrafter
from ..models.ouro import OuroDrafter
from ..models.profiles import PROFILES


def read_config(directory, profile=None):
    metadata = json.loads((Path(directory) / "metadata.json").read_text())
    if metadata.get("format_version") != 2 or metadata.get("smoke_test_only"):
        raise ValueError("Expected a trained v2 LoopMax checkpoint")
    contract = metadata["contract"]
    for key, expected in {"memory_prefix": "position < anchor", "mask_embedding": "frozen_target_lookup",
                          "label_alignment": "same_position"}.items():
        if contract.get(key) != expected:
            raise ValueError(f"Invalid checkpoint contract: {key}")
    cfg = contract["config"]
    if profile is None:
        profile = PROFILES.get(cfg.get("target_model"))
        if profile is None:
            raise ValueError(f"Unknown checkpoint target: {cfg.get('target_model')}")
    # The first Ouro exports predate the explicit architecture field.
    if (cfg.get("drafter_architecture", "ouro_attention") != profile.architecture
            or cfg.get("architecture", "attention_only") != "attention_only"
            or cfg.get("target_model") != profile.model_id or cfg.get("target_revision") != profile.revision
            or cfg.get("memory_loop") != profile.full_depth or cfg.get("block_size") != 16
            or cfg.get("mask_token_id") != 0 or cfg.get("dtype") not in ("bfloat16", "float32")):
        raise ValueError(f"Incompatible attention adapter for {profile.model_id}@{profile.revision}")
    return cfg, metadata.get("drafter_architecture_config")


def load_drafter(model, profile, directory):
    directory = Path(directory)
    cfg, exported = read_config(directory, profile)
    if profile.architecture == "huginn_attention":
        drafter = HuginnDrafter(model, draft_loops=cfg.get("draft_loops", 1), attention_backend="sdpa")
        description = json.loads((directory / "draft_config.json").read_text())
        if description != exported or description != drafter.architecture_config():
            raise ValueError("Huginn draft_config.json disagrees with the attention architecture")
    else:
        drafter = OuroDrafter(model, checkpoint_layers=False)
    path = directory / "drafter.safetensors"
    check_weights(path, drafter.state_dict(), cfg["dtype"])
    drafter.load_state_dict(load_file(path), strict=True)
    return drafter.eval().requires_grad_(False)


def check_weights(path, expected, saved_dtype):
    """Check keys, shapes and dtypes from the Safetensors header before allocating weights."""
    dtype = {"bfloat16": "BF16", "float32": "F32"}[saved_dtype]
    with safe_open(path, framework="pt", device="cpu") as handle:
        if set(handle.keys()) != set(expected):
            raise ValueError("Checkpoint does not contain the expected attention tensors")
        for key, tensor in expected.items():
            saved = handle.get_slice(key)
            if tuple(saved.get_shape()) != tuple(tensor.shape) or saved.get_dtype() != dtype:
                raise ValueError(f"Incompatible checkpoint tensor: {key}")
