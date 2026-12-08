"""The training contract of a LoopMax drafter.

A drafter directory holds config.json (for SGLang's draft model probe), metadata.json and
drafter.safetensors (attention projections only). `loopmax-export` writes it from a training
checkpoint, see the LoopMax README.
"""

import json
from pathlib import Path

# Target -> (pinned revision, drafter architecture). The drafter reads the target's final KV.
TARGETS = {
    "ByteDance/Ouro-1.4B": ("574fa66cb8bf5abdc979642d01cf2b79b16bfab1", "ouro_attention"),
    "ByteDance/Ouro-2.6B": ("1ed04250da1a9936042725d302e81c8fa2ab5abd", "ouro_attention"),
    "tomg-group-umd/huginn-0125": ("bb6621b65e90b6a4b9b29ef88dc83866d450470c", "huginn_attention"),
}
ARCHITECTURES = {"ouro": "ouro_attention", "huginn_raven": "huginn_attention"}
CONTRACT = {"mask_embedding": "frozen_target_lookup", "label_alignment": "same_position",
            "memory_prefix": "position < anchor"}


def _metadata(directory):
    metadata = json.loads((Path(directory) / "metadata.json").read_text())
    if metadata.get("format_version") != 2 or metadata.get("smoke_test_only"):
        raise ValueError("Expected a trained LoopMax v2 checkpoint")
    return metadata


def read_contract(directory, model):
    """The checkpoint's training configuration, after checking that it was trained for `model`."""
    contract = _metadata(directory).get("contract", {})
    config = contract.get("config", {})
    for key, value in CONTRACT.items():
        if contract.get(key) != value:
            raise ValueError(f"Incompatible LoopMax checkpoint contract: {key}")
    revision, architecture = TARGETS.get(config.get("target_model"), (None, None))
    expected = {"target_revision": revision, "memory_loop": model.recurrent_steps, "block_size": 16,
                "mask_token_id": 0}
    if revision is None or any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Incompatible LoopMax checkpoint configuration")
    # The first Ouro exports predate the explicit architecture field.
    if (config.get("drafter_architecture", "ouro_attention") != architecture
            or ARCHITECTURES.get(model.config.model_type) != architecture):
        raise ValueError("The drafter was trained for another target architecture")
    path = Path(getattr(model.config, "_name_or_path", "") or "")
    if path.parent.name == "snapshots" and path.name != revision:
        raise ValueError("The loaded target revision differs from the draft checkpoint")
    if config.get("dtype") not in ("bfloat16", "float32"):
        raise ValueError("LoopMax checkpoint tensors must be BF16 or FP32")
    return config
