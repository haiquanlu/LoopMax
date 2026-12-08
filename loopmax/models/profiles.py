"""Pinned Transformers snapshots shared by preparation, training and inference."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

HUGINN_MODEL = "tomg-group-umd/huginn-0125"


@dataclass(frozen=True)
class TargetProfile:
    model_id: str
    revision: str
    layers: int
    hidden_size: int
    vocab_size: int
    full_depth: int
    shallow_depth: int
    config_hash: str

    @property
    def architecture(self):
        return "huginn_attention" if self.model_id == HUGINN_MODEL else "ouro_attention"


PROFILES = {p.model_id: p for p in (
    TargetProfile("ByteDance/Ouro-1.4B", "574fa66cb8bf5abdc979642d01cf2b79b16bfab1",
                  24, 2048, 49152, 4, 1, "ce9cc13da41591b8b4deca053d7dfee06424c0228628ee862ea86d725bc163f3"),
    TargetProfile("ByteDance/Ouro-2.6B", "1ed04250da1a9936042725d302e81c8fa2ab5abd",
                  48, 2048, 49152, 4, 1, "23b5c6942a9f0ca8619fb15acfaca93e02c169cdc4e03dbceb4d8a2df145697a"),
    TargetProfile(HUGINN_MODEL, "bb6621b65e90b6a4b9b29ef88dc83866d450470c",
                  8, 5280, 65536, 32, 8, "e9fe79df06a783ca33a76038c59a715b6a62f15c4a5b17b9681e697fea46c79c"),
)}

def resolve_snapshot(profile, local_path=None, *, tokenizer_only=False):
    if local_path is None:
        from huggingface_hub import snapshot_download

        files = ["*.json", "*.txt", "*.jinja"]
        if not tokenizer_only:
            files.append("*.safetensors")
        local_path = snapshot_download(profile.model_id, revision=profile.revision, allow_patterns=files)
    path = Path(local_path).expanduser().resolve()
    tokenizer_hash = ("9cc201a5061b70aba0d227ef9766fcfe21e0989e0c0ba442b4d7732c4de12308"
                      if profile.model_id == HUGINN_MODEL else
                      "fcb808fe5e7642f5299be28aea07fc7f6d4f4364c3ac5e408e15a772cbc8fa8d")
    for name, expected in (("config.json", profile.config_hash), ("tokenizer.json", tokenizer_hash)):
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} does not match {profile.model_id}@{profile.revision}")
    return path


def load_tokenizer(profile, path):
    from transformers import GPT2TokenizerFast, PreTrainedTokenizerFast

    huginn = profile.model_id == HUGINN_MODEL
    tokenizer_class = PreTrainedTokenizerFast if huginn else GPT2TokenizerFast
    tokenizer = tokenizer_class.from_pretrained(str(path), local_files_only=True)
    if len(tokenizer) != profile.vocab_size:
        raise ValueError(f"Unexpected vocabulary for {profile.model_id}")
    tokenizer.truncation_side = "right"
    return tokenizer


def load_model(profile, path, *, device, dtype):
    if profile.model_id == HUGINN_MODEL:
        from .backbones.huginn import RavenForCausalLM as target_class
    else:
        from .backbones.ouro import OuroForCausalLM as target_class

    model, info = target_class.from_pretrained(
        str(path), dtype=dtype, attn_implementation="sdpa", local_files_only=True,
        use_safetensors=True, output_loading_info=True,
    )
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete target weights for {profile.model_id}: {info}")
    config = model.config
    if (config.hidden_size, config.num_hidden_layers, config.vocab_size) != (
            profile.hidden_size, profile.layers, profile.vocab_size):
        raise ValueError(f"Unexpected target dimensions for {profile.model_id}")
    return model.to(device).eval().requires_grad_(False)
