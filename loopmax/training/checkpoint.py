"""Atomic drafter checkpoints and strict semantic resume contracts."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import uuid

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file


def content_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_fingerprint() -> dict:
    root = Path(__file__).resolve().parent
    package = root.parent
    return {str(p.relative_to(package)): content_hash(p)
            for directory in (root, package / "models") for p in sorted(directory.rglob("*.py"))}


def _architecture_config(drafter) -> dict | None:
    export = getattr(drafter, "architecture_config", None)
    if export is None:
        return None
    value = export()
    if not isinstance(value, dict):
        raise TypeError("architecture_config() must return a configuration dictionary")
    # Normalize tuple-valued architecture fields just like the resume contract.
    return json.loads(json.dumps(value))


def capture_rng() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        if not torch.cuda.is_available():
            raise ValueError("A CUDA training checkpoint requires CUDA for exact resume")
        torch.cuda.set_rng_state(state["cuda"])


def raise_collective_error(error: Exception | None, action: str) -> None:
    """Surface I/O failures on every rank before entering subsequent collectives."""
    if not dist.is_initialized():
        if error is not None:
            raise error
        return
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, None if error is None else f"{type(error).__name__}: {error}")
    failures = [f"rank {rank}: {message}" for rank, message in enumerate(errors) if message]
    if failures:
        raise RuntimeError(f"{action} failed: " + "; ".join(failures))


def validate_output_directory(directory, *, resume, step, contract) -> None:
    """Check a resume destination collectively without writing any run metadata."""
    error = None
    if not dist.is_initialized() or dist.get_rank() == 0:
        try:
            directory = Path(directory)
            if directory.exists() and any(directory.iterdir()):
                if not resume:
                    raise FileExistsError("Fresh training requires an empty run directory; use --resume explicitly")
                path = directory / "contract.json"
                if not path.is_file() or json.loads(path.read_text()) != contract:
                    raise ValueError("Resume output belongs to a different or unrecognized run; use a new empty output directory")
                identity_path = directory / "run_identity.json"
                if identity_path.is_symlink():
                    raise ValueError("Run identity must not be a symlink")
                if identity_path.exists():
                    target_id = json.loads(identity_path.read_text()).get("run_id")
                    source_id = json.loads((Path(resume) / "metadata.json").read_text()).get("run_id")
                    if not source_id or target_id != source_id:
                        raise ValueError("Resume output has a different run identity; use a new empty output directory")
                later = [p.name for p in directory.iterdir()
                         if re.fullmatch(r"checkpoint-\d{8,}", p.name)
                         and int(p.name.removeprefix("checkpoint-")) > step]
                if later:
                    raise FileExistsError(
                        "Resume would rewind existing checkpoints; use a new empty output directory: "
                        + ", ".join(sorted(later))
                    )
        except Exception as exc:
            error = exc
    raise_collective_error(error, "Output preflight")


def _run_id(directory: Path) -> str:
    """A local ownership marker; pre-existing unmarked checkpoints are never pruned."""
    path = directory / "run_identity.json"
    if path.is_symlink():
        raise ValueError("Run identity must not be a symlink")
    if path.exists():
        value = json.loads(path.read_text())["run_id"]
        if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{32}", value):
            raise ValueError("Invalid run identity")
        return value
    value = uuid.uuid4().hex
    temporary = path.with_name(path.name + ".tmp-" + value)
    temporary.write_text(json.dumps({"run_id": value}) + "\n")
    os.replace(temporary, path)
    return value


def _prune_checkpoints(directory: Path, *, contract, run_id: str, limit: int) -> None:
    if limit == 0:
        return
    owned = []
    for path in directory.iterdir():
        if (path.is_symlink() or not path.is_dir()
                or not re.fullmatch(r"checkpoint-\d{8,}", path.name)):
            continue
        files = [path / name for name in ("metadata.json", "drafter.safetensors", "training.pt")]
        if any(p.is_symlink() or not p.is_file() for p in files):
            continue
        try:
            metadata = json.loads(files[0].read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(metadata, dict):
            continue
        step = int(path.name.removeprefix("checkpoint-"))
        if (metadata.get("format_version") in (1, 2) and metadata.get("run_id") == run_id
                and metadata.get("contract") == contract and metadata.get("step") == step):
            owned.append((step, path))
    for _, path in sorted(owned)[:-limit]:
        shutil.rmtree(path)


def save_checkpoint(directory, *, drafter, backend, contract, step, cursor,
                    max_checkpoints: int = 2) -> Path:
    """Collectively gather weights and atomically publish rank-local FSDP state."""
    distributed = dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1
    destination = Path(directory) / f"checkpoint-{step:08d}"
    box = [None]
    error = None
    if rank == 0:
        try:
            if type(max_checkpoints) is not int or max_checkpoints < 0:
                raise ValueError("max_checkpoints must be a nonnegative integer")
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(f"Refusing to replace checkpoint {destination}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            run_id = _run_id(destination.parent)
            temporary = destination.with_name(destination.name + ".tmp-" + uuid.uuid4().hex)
            temporary.mkdir()
            box[0] = (str(temporary), run_id)
        except Exception as exc:
            error = exc
    raise_collective_error(error, "Checkpoint save")
    if distributed:
        dist.broadcast_object_list(box, src=0)
    temporary, run_id = Path(box[0][0]), box[0][1]
    try:
        rng = capture_rng()
        states = [None] * world if distributed else [rng]
        if distributed:
            dist.all_gather_object(states, rng)
        # Native FSDP state_dict enters collectives; every rank must call it.
        backend_state = backend.state_dict()
        replicated = backend.optimizer_state_is_replicated
        error = None
        try:
            local_state = {k: v for k, v in backend_state.items() if k != "model"}
            if not replicated:
                torch.save(local_state, temporary / f"training_rank{rank}.pt")
            if rank == 0:
                full_weights = backend.export_drafter_state(backend_state, drafter)
                weights = {k: v.detach().cpu().contiguous() for k, v in full_weights.items()}
                save_file(weights, str(temporary / "drafter.safetensors"))
                torch.save({"backend": local_state if replicated else None,
                            "rng_by_rank": states, "step": step, "cursor": cursor},
                           temporary / "training.pt")
                metadata = {"format_version": 2, "contract": contract, "step": step,
                            "cursor": cursor, "run_id": run_id, "world_size": world,
                            "optimizer_state_is_replicated": replicated}
                architecture = _architecture_config(drafter)
                if architecture is not None:
                    metadata["drafter_architecture_config"] = architecture
                    (temporary / "draft_config.json").write_text(
                        json.dumps(architecture, indent=2) + "\n")
                (temporary / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        except Exception as exc:
            error = exc
        raise_collective_error(error, "Checkpoint save")
        error = None
        if rank == 0:
            try:
                # Publish only after every optimizer shard is durable.
                os.replace(temporary, destination)
                _prune_checkpoints(destination.parent, contract=contract, run_id=run_id,
                                   limit=max_checkpoints)
            except Exception as exc:
                error = exc
        raise_collective_error(error, "Checkpoint save")
    except Exception:
        if rank == 0 and temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)
        raise
    return destination


def load_checkpoint(directory, *, drafter, backend, contract) -> tuple[int, int]:
    # Read and validate on all ranks BEFORE native FSDP model-load collectives.
    # A missing rank-local file must not leave peers blocked in all-gather.
    error = None
    state = None
    try:
        state = _read_checkpoint_local(directory, drafter=drafter, backend=backend,
                                       contract=contract)
    except Exception as exc:
        error = exc
    raise_collective_error(error, "Checkpoint load")
    if dist.is_initialized():
        identities = [None] * dist.get_world_size()
        dist.all_gather_object(identities, state["identity"])
        if len(set(identities)) != 1:
            raise ValueError("Checkpoint load resolves to different run/step identities across ranks: "
                             + repr(identities))
    error = None
    try:
        backend.load_state_dict(state["backend"])
        restore_rng(state["rng"])
    except Exception as exc:
        error = exc
    raise_collective_error(error, "Checkpoint load")
    return state["step"], state["cursor"]


def _read_checkpoint_local(directory, *, drafter, backend, contract) -> dict:
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text())
    if metadata.get("format_version") != 2:
        raise ValueError("Unsupported checkpoint format; start a new native-backend experiment")
    if metadata["contract"] != contract:
        different = sorted(k for k in set(metadata["contract"]) | set(contract)
                           if metadata["contract"].get(k) != contract.get(k))
        raise ValueError(f"Resume contract mismatch: {different}; start a new experiment")
    architecture = _architecture_config(drafter)
    stored_architecture = metadata.get("drafter_architecture_config")
    if architecture != stored_architecture:
        raise ValueError("Checkpoint drafter architecture differs from the current model")
    if architecture is not None:
        exported = json.loads((directory / "draft_config.json").read_text())
        if exported != architecture:
            raise ValueError("Checkpoint draft_config.json disagrees with model architecture")
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    if metadata.get("world_size") != world:
        raise ValueError("Checkpoint shard count differs from this training world")
    # Only read training state from a trusted checkpoint produced by this project.
    shared = torch.load(directory / "training.pt", map_location="cpu", weights_only=False)
    if (shared["step"], shared["cursor"]) != (metadata["step"], metadata["cursor"]):
        raise ValueError("Checkpoint state and metadata disagree")
    if len(shared["rng_by_rank"]) != world:
        raise ValueError("Checkpoint RNG rank count differs from this training world")
    replicated = metadata["optimizer_state_is_replicated"]
    if replicated != backend.optimizer_state_is_replicated:
        raise ValueError("Checkpoint optimizer sharding differs from the current backend")
    native = (shared["backend"] if replicated else torch.load(
        directory / f"training_rank{rank}.pt", map_location="cpu", weights_only=False))
    backend.validate_state_dict(native)
    weights = load_file(str(directory / "drafter.safetensors"))
    native["model"] = backend.import_drafter_state(weights, drafter)
    contract_digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    identity = (metadata["run_id"], shared["step"], shared["cursor"], contract_digest)
    return {"backend": native, "rng": shared["rng_by_rank"][rank], "identity": identity,
            "step": shared["step"], "cursor": shared["cursor"]}
