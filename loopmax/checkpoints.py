"""Find a trained drafter, and export it for inference.

Training writes numbered checkpoints that also hold optimizer state. An export keeps what inference
reads (config.json, metadata.json, drafter.safetensors and, for Huginn, draft_config.json): the
Transformers backend and SGLang both load it, and it is the folder to upload to the Hub.

    loopmax-export RUN_OR_CHECKPOINT OUTPUT
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

# What a drafter was trained for; both backends check it against the target they load.
CONTRACT = ("mask_embedding", "label_alignment", "memory_prefix")
CONFIG = ("target_model", "target_revision", "memory_loop", "block_size", "mask_token_id", "dtype",
          "drafter_architecture", "draft_loops")


def resolve_checkpoint(path):
    """A checkpoint or export directory, the last saved step of a training run, or a drafter on the Hub."""
    directory = Path(path).expanduser()
    if not directory.is_dir():
        if directory.is_absolute() or len(directory.parts) != 2:
            raise FileNotFoundError(f"Checkpoint directory does not exist: {directory}")
        from huggingface_hub import snapshot_download

        # "organization/name": an exported drafter on the Hugging Face Hub.
        directory = Path(snapshot_download(directory.as_posix(), allow_patterns=["*.json", "drafter.safetensors"]))
    if (directory / "metadata.json").is_file():
        if not (directory / "drafter.safetensors").is_file():
            raise FileNotFoundError(f"Adapter weights are missing in {directory}")
        return directory

    steps = {}
    for child in directory.glob("checkpoint-*"):
        match = re.fullmatch(r"checkpoint-([0-9]{8,})", child.name)
        if match and (child / "metadata.json").is_file() and (child / "drafter.safetensors").is_file():
            steps[int(match[1])] = child
    if not steps:
        raise FileNotFoundError(f"No saved LoopMax checkpoint in {directory}")
    return steps[max(steps)]


def export_checkpoint(source, output):
    source, output = resolve_checkpoint(source).resolve(), Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    metadata = json.loads((source / "metadata.json").read_text())
    if metadata.get("format_version") != 2 or metadata.get("smoke_test_only"):
        raise ValueError("Expected a trained v2 LoopMax checkpoint")
    contract = metadata["contract"]
    config = {name: contract["config"][name] for name in CONFIG if name in contract["config"]}
    exported = {"format_version": 2, "step": metadata.get("step"),
                "contract": {**{name: contract[name] for name in CONTRACT}, "config": config}}
    files = {"config.json": {"model_type": "loopmax_draft", "architectures": ["LoopMaxDraft"],
                             "target_model": config["target_model"], "target_revision": config["target_revision"],
                             "block_size": config["block_size"]}}
    if "drafter_architecture_config" in metadata:
        exported["drafter_architecture_config"] = files["draft_config.json"] = metadata["drafter_architecture_config"]
    files["metadata.json"] = exported
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".loopmax-export-", dir=output.parent) as temporary:
        staging = Path(temporary) / output.name
        staging.mkdir()
        try:
            # The weights are large: share them with the checkpoint when both are on one filesystem.
            os.link(source / "drafter.safetensors", staging / "drafter.safetensors")
        except OSError:
            shutil.copyfile(source / "drafter.safetensors", staging / "drafter.safetensors")
        for name, data in files.items():
            (staging / name).write_text(json.dumps(data, indent=2) + "\n")
        staging.rename(output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help="Training run or checkpoint directory")
    parser.add_argument("output", type=Path, help="New directory for the exported drafter")
    args = parser.parse_args(argv)
    print(export_checkpoint(args.checkpoint, args.output))


if __name__ == "__main__":
    main()
