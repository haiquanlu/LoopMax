"""Token data for Ouro and Huginn drafter training.

Render the target chat template,
retokenize the complete dialogue, and supervise every assistant span. The same
canonical input IDs supply teacher memory and draft labels; generation-time
raw token IDs are provenance only and do not control training supervision.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from functools import lru_cache
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import sqlite3
import tempfile
from typing import Any, TYPE_CHECKING
import unicodedata
import zlib

if TYPE_CHECKING:
    import torch


IGNORE_INDEX = -100
SCHEMA_VERSION = 2
RAW_IDS_POLICY = "ignored_text_retokenized_v3"
ASSISTANT_SPAN_POLICY = "ouro_chatml_all_turns_v1"
HUGINN_SPAN_POLICY = "huginn_chat_template_generation_mask_v1"


class TokenizationError(ValueError):
    """A rejected record, with a stable machine-readable reason."""

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        super().__init__(f"{reason}: {detail}" if detail else reason)


@dataclass
class TokenRecord:
    input_ids: list[int]
    response_ids: list[int]
    id: str = ""
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.input_ids) != len(self.response_ids):
            raise ValueError("input_ids and response_ids lengths differ")


@dataclass
class DraftBlocks:
    input_ids: torch.Tensor
    positions: torch.Tensor
    labels: torch.Tensor
    anchors: torch.Tensor

    def __len__(self) -> int:
        return self.input_ids.shape[0]


def valid_anchor_positions(record: TokenRecord) -> list[int]:
    """Both the anchor and its first label must be in one assistant turn."""
    segments = record.response_ids
    return [i for i in range(len(segments) - 1)
            if segments[i] >= 0 and segments[i] == segments[i + 1]]


def blocks_from_record(
    record: TokenRecord,
    num_anchors: int = 512,
    block_size: int = 16,
    mask_token_id: int = 0,
    generator: torch.Generator | None = None,
) -> DraftBlocks:
    import torch

    if num_anchors < 1 or block_size < 2 or mask_token_id < 0:
        raise ValueError("num_anchors >= 1, block_size >= 2 and mask_token_id >= 0 required")
    valid = torch.tensor(valid_anchor_positions(record), dtype=torch.long)
    if len(valid) > num_anchors:
        valid = valid[torch.randperm(len(valid), generator=generator)[:num_anchors]]
    # Sorting is an execution convenience, not an additional sampling decision.
    anchors = valid.sort().values
    positions = anchors[:, None] + torch.arange(block_size, dtype=torch.long)[None, :]
    inputs = torch.full(positions.shape, mask_token_id, dtype=torch.long)
    labels = torch.full(positions.shape, IGNORE_INDEX, dtype=torch.long)
    for row, anchor in enumerate(anchors.tolist()):
        inputs[row, 0] = record.input_ids[anchor]
        segment = record.response_ids[anchor]
        for offset in range(1, block_size):
            position = anchor + offset
            if position >= len(record.input_ids) or record.response_ids[position] != segment:
                break  # Never resume supervision after a turn boundary.
            labels[row, offset] = record.input_ids[position]
    return DraftBlocks(inputs, positions, labels, anchors)


def _tokenizer_spec(tokenizer: Any) -> tuple[int, str]:
    vocab = tokenizer.get_vocab()
    if tokenizer.eos_token_id is None:
        raise TokenizationError("tokenizer_contract", "missing EOS")
    if "<|im_end|>" in vocab:
        return len(tokenizer), ASSISTANT_SPAN_POLICY
    if all(token in vocab for token in ("<|begin_header|>", "<|end_header|>", "<|end_turn|>")):
        return len(tokenizer), HUGINN_SPAN_POLICY
    raise TokenizationError("tokenizer_contract", "unrecognized Ouro/Huginn chat tokens")


def _canonical_text_tokens(tokenizer: Any, messages: list[dict], span_policy: str) -> tuple[list[int], list[int]]:
    if span_policy == HUGINN_SPAN_POLICY:
        # The published Huginn template marks assistant content and end_turn
        # with {% generation %}. Headers and the final end_text stay masked.
        encoding = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False,
            return_dict=True, return_assistant_tokens_mask=True,
        )
        ids, mask = encoding["input_ids"], encoding["assistant_masks"]
        if len(ids) != len(mask) or not any(mask):
            raise TokenizationError("tokenizer_contract", "invalid Huginn assistant mask")
        return ids, _response_segments(mask)
    return _ouro_text_tokens(tokenizer, messages)


def _ouro_text_tokens(tokenizer: Any, messages: list[dict]) -> tuple[list[int], list[int]]:
    """Map assistant text and its closing turn marker into the whole-dialogue token sequence."""
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    ids = tokenizer.encode(text, add_special_tokens=False)
    mask = [False] * len(ids)
    for match in re.finditer(r"<\|im_start\|>assistant\n(.*?(?:<\|im_end\|>|$))", text, re.DOTALL):
        start, end = match.span(1)
        left = min(len(ids), len(tokenizer.encode(text[:start], add_special_tokens=False)))
        right = min(len(ids), len(tokenizer.encode(text[:end], add_special_tokens=False)))
        mask[left:right] = [True] * (right - left)
    return ids, _response_segments(mask)


def _response_segments(loss_mask) -> list[int]:
    response_ids: list[int] = []
    turn_id = -1
    previous = False
    for supervised in loss_mask:
        if supervised and not previous:
            turn_id += 1
        response_ids.append(turn_id if supervised else -1)
        previous = bool(supervised)
    return response_ids


def tokenize_record(
    row: dict[str, Any], tokenizer: Any, max_seq_length: int = 4096,
    *, keep_invalid: bool = False, tokenizer_spec: tuple[int, str] | None = None,
) -> TokenRecord | None:
    """Build one right-truncated dialogue view using the native chat template.

    All assistant turns, including native template closing markers, are
    supervised using the target template. Historical raw/text
    round-trip differences never remove supervision. ``finish_reason`` is
    provenance only; the native template closes length-stopped replies too.
    Right truncation slices this canonical sequence without appending EOS.
    ``keep_invalid`` is for preprocessing statistics, not training.
    """
    if max_seq_length < 2:
        raise ValueError("max_seq_length must be >= 2")
    if row.get("status", "success") != "success":
        raise TokenizationError("not_success")
    messages = row.get("conversations", row.get("messages"))
    if not isinstance(messages, list) or not messages:
        raise TokenizationError("invalid_messages")
    if any(not isinstance(m, dict) or m.get("role") not in {"system", "user", "assistant"}
           or not isinstance(m.get("content"), str) for m in messages):
        raise TokenizationError("invalid_messages")
    assistants = [i for i, message in enumerate(messages) if message["role"] == "assistant"]
    if not assistants or assistants[-1] != len(messages) - 1:
        raise TokenizationError("invalid_turn_order")
    if any(messages[i - 1]["role"] != "user" for i in assistants if i > 0) or assistants[0] == 0:
        raise TokenizationError("invalid_turn_order")
    vocab_size, span_policy = tokenizer_spec or _tokenizer_spec(tokenizer)
    input_ids, response_ids = _canonical_text_tokens(tokenizer, messages, span_policy)
    if any(type(token) is not int or not 0 <= token < vocab_size for token in input_ids):
        raise TokenizationError("tokenizer_contract", "invalid canonical token IDs")
    regeneration = row.get("regeneration")
    turns = regeneration.get("turns", []) if isinstance(regeneration, dict) else []
    finish_reasons = [turn.get("finish_reason") for turn in turns if isinstance(turn, dict)] \
        if isinstance(turns, list) else []
    original_length = len(input_ids)
    original_supervised = sum(segment >= 0 for segment in response_ids)
    input_ids = input_ids[:max_seq_length]
    response_ids = response_ids[:max_seq_length]
    record = TokenRecord(
        input_ids=input_ids, response_ids=response_ids,
        id=str(row.get("id", "")), source=str(row.get("source", "unknown")),
        metadata={
            "original_length": original_length,
            "truncated_tokens": max(0, original_length - max_seq_length),
            "truncated_supervised_tokens": original_supervised - sum(s >= 0 for s in response_ids),
            "finish_reasons": finish_reasons,
            "raw_ids_policy": RAW_IDS_POLICY,
            "assistant_span_policy": span_policy,
            "origin": row.get("origin"),
        },
    )
    return record if keep_invalid or valid_anchor_positions(record) else None


def _hash(value: Any) -> str:
    serialized = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode()).hexdigest()


def _identity_keys(row: dict[str, Any]) -> list[str]:
    """Link dialogue IDs and normalized initial questions across sources."""
    user = next(m["content"] for m in row.get("conversations", row.get("messages")) if m["role"] == "user")
    question = " ".join(unicodedata.normalize("NFKC", user).casefold().split())
    # Initial question identifies the task; generic later followups such as
    # 'continue' must not collapse unrelated tasks into one giant component.
    keys = ["question:" + _hash(question)]
    if row.get("id") is not None:
        keys.append("dialogue:" + _hash([(row.get("origin") or {}).get("dataset"), str(row["id"])]))
    return keys


class _DiskGroups:
    """SQLite union-find: split duplicate questions/IDs without holding all rows."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self.db = connection
        self.db.execute("CREATE TABLE groups (key TEXT PRIMARY KEY, parent TEXT NOT NULL)")

    def root(self, key: str) -> str:
        path = []
        while True:
            row = self.db.execute("SELECT parent FROM groups WHERE key=?", (key,)).fetchone()
            if row is None:
                self.db.execute("INSERT INTO groups VALUES (?, ?)", (key, key))
                root = key
                break
            if row[0] == key:
                root = key
                break
            path.append(key)
            key = row[0]
        if path:
            self.db.executemany("UPDATE groups SET parent=? WHERE key=?", ((root, p) for p in path))
        return root

    def join(self, keys: list[str]) -> str:
        roots = {self.root(key) for key in keys}
        root = min(roots)
        self.db.executemany("UPDATE groups SET parent=? WHERE key=?", ((root, r) for r in roots))
        return root


def _stat(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "device": stat.st_dev, "inode": stat.st_ino}


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_dataset(
    input_path: str | Path,
    output_dir: str | Path,
    tokenizer: Any,
    tokenizer_revision: str,
    max_seq_length: int = 4096,
    val_fraction: float = 0.01,
    seed: int = 42,
    train_limit: int | None = None,
    max_records: int | None = None,
) -> dict[str, Any]:
    """Build an immutable, indexed dataset with a grouped validation split."""
    source = Path(input_path).resolve()
    destination = Path(output_dir).resolve()
    if not 0 <= val_fraction < 1 or (train_limit is not None and train_limit < 1):
        raise ValueError("0 <= val_fraction < 1 and positive train_limit required")
    if max_records is not None and max_records < 1:
        raise ValueError("max_records must be positive")
    if destination.exists():
        raise FileExistsError(f"Refusing to replace prepared data: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    database = staging / "tokens.sqlite3"
    connection: sqlite3.Connection | None = None
    try:
        before = _stat(source)
        tokenizer_spec = _tokenizer_spec(tokenizer)
        digest = hashlib.sha256()
        connection = sqlite3.connect(database)
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.execute("PRAGMA cache_size=-16384")
        connection.execute("CREATE TABLE records (id INTEGER PRIMARY KEY, payload BLOB NOT NULL, "
                           "group_key TEXT NOT NULL, sample_hash TEXT NOT NULL, source TEXT NOT NULL, split TEXT)")
        connection.execute("CREATE TABLE sample_index (split TEXT, position INTEGER, record_id INTEGER, "
                           "PRIMARY KEY(split, position)) WITHOUT ROWID")
        groups = _DiskGroups(connection)
        counts: Counter = Counter()
        per_source: dict[str, Counter] = defaultdict(Counter)
        rejection_examples: dict[str, list[str]] = defaultdict(list)
        with source.open("rb") as stream:
            for line_number, raw_line in enumerate(stream, 1):
                if max_records is not None and counts["input_records"] >= max_records:
                    break
                digest.update(raw_line)
                if not raw_line.strip():
                    continue
                counts["input_records"] += 1
                try:
                    row = json.loads(raw_line)
                except (ValueError, UnicodeDecodeError) as exc:
                    raise ValueError(f"Malformed JSON on line {line_number}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"Expected a JSON object on line {line_number}")
                name = str(row.get("source", "unknown"))
                stats = per_source[name]
                stats["input_records"] += 1
                try:
                    record = tokenize_record(row, tokenizer, max_seq_length, keep_invalid=True,
                                             tokenizer_spec=tokenizer_spec)
                except TokenizationError as exc:
                    counts["rejected_" + exc.reason] += 1
                    stats["rejected_" + exc.reason] += 1
                    if len(rejection_examples[exc.reason]) < 5:
                        rejection_examples[exc.reason].append(str(row.get("id", line_number)))
                    continue
                assert record is not None
                for metric in ("truncated_tokens", "truncated_supervised_tokens"):
                    counts[metric] += record.metadata[metric]
                    stats[metric] += record.metadata[metric]
                if record.metadata["truncated_tokens"]:
                    counts["right_truncated_records"] += 1
                    stats["right_truncated_records"] += 1
                if not valid_anchor_positions(record):
                    counts["rejected_no_valid_anchor"] += 1
                    stats["rejected_no_valid_anchor"] += 1
                    continue
                group = groups.join(_identity_keys(row))
                payload = zlib.compress(json.dumps(asdict(record), ensure_ascii=False,
                                                   separators=(",", ":")).encode(), level=1)
                sample_hash = _hash([seed, row.get("id"), name, line_number])
                connection.execute("INSERT INTO records VALUES (?,?,?,?,?,NULL)",
                                   (line_number, payload, group, sample_hash, name))
                counts["valid_records"] += 1
                stats["valid_records"] += 1
                if counts["input_records"] % 1000 == 0:
                    connection.commit()
        if _stat(source) != before:
            raise RuntimeError("Input changed during preparation; use a completed immutable snapshot")
        # Resolve components only after the final row: a late duplicate can join
        # two earlier groups. Hashing individual rows would leak these groups.
        threshold = int(val_fraction * 2**256)
        for record_id, key in connection.execute("SELECT id, group_key FROM records ORDER BY id"):
            root = groups.root(key)
            split = "validation" if int(_hash([seed, root]), 16) < threshold else "train"
            connection.execute("UPDATE records SET split=?, group_key=? WHERE id=?", (split, root, record_id))
        for split in ("train", "validation"):
            query = "SELECT id FROM records WHERE split=? ORDER BY "
            query += "sample_hash" if split == "train" and train_limit is not None else "id"
            arguments: tuple[Any, ...] = (split,)
            if split == "train" and train_limit is not None:
                query += " LIMIT ?"
                arguments += (train_limit,)
            count = 0
            for position, (record_id,) in enumerate(connection.execute(query, arguments)):
                connection.execute("INSERT INTO sample_index VALUES (?,?,?)", (split, position, record_id))
                count += 1
            counts[split + "_records"] = count
        if counts["train_records"] == 0:
            raise ValueError("No valid training records after filtering and split")
        split_sources = {
            split: dict(connection.execute(
                "SELECT records.source, COUNT(*) FROM sample_index JOIN records "
                "ON records.id=sample_index.record_id WHERE sample_index.split=? GROUP BY records.source",
                (split,),
            )) for split in ("train", "validation")
        }
        connection.commit()
        connection.close()
        connection = None
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "input": {"processed_bytes_sha256": digest.hexdigest(),
                      "max_records": max_records},
            "tokenizer": {"revision": tokenizer_revision, "vocab_size": len(tokenizer),
                          "chat_template_sha256": _hash(tokenizer.chat_template)},
            "preprocessing": {"max_seq_length": max_seq_length, "truncation_side": "right",
                              "raw_ids_policy": RAW_IDS_POLICY,
                              "assistant_span_policy": tokenizer_spec[1],
                              "split_policy": "dialogue_and_normalized_initial_question_components_v1",
                              "val_fraction": val_fraction, "seed": seed, "train_limit": train_limit},
            "counts": dict(counts), "sources": {key: dict(value) for key, value in per_source.items()},
            "split_sources": split_sources, "rejection_examples": dict(rejection_examples),
            "database": {"file": database.name, "size": database.stat().st_size,
                         "sha256": _file_hash(database)},
        }
        manifest["fingerprint"] = _hash(manifest)
        manifest["database_mtime_ns"] = database.stat().st_mtime_ns
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        # Publishing a finished directory prevents training a partial snapshot.
        if destination.exists():
            raise FileExistsError(destination)
        staging.rename(destination)
        return manifest
    except BaseException:
        if connection is not None:
            connection.close()
        # NFS can release a .nfs* journal between rmtree's scandir and unlink.
        def handle_cleanup_error(_func, _path, exc_info):
            if not isinstance(exc_info[1], FileNotFoundError):
                raise exc_info[1]
        shutil.rmtree(staging, onerror=handle_cleanup_error)
        raise


@lru_cache(maxsize=8)
def _hash_after_move(path, size, mtime_ns, ctime_ns):
    # Both splits open the same immutable database in each trainer process.
    return _file_hash(path)


class IndexedTokenDataset:
    """One indexed SQLite lookup per dialogue; process-local read-only handles."""

    def __init__(self, directory: str | Path, split: str = "train") -> None:
        self.directory = Path(directory).resolve()
        self.split = "validation" if split == "val" else split
        if self.split not in {"train", "validation"}:
            raise ValueError("split must be train or validation")
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        identity = dict(self.manifest)
        self.fingerprint = identity.pop("fingerprint")
        version = identity.get("schema_version")
        expected = identity["database"]
        original_mtime = (identity.pop("database_mtime_ns", None) if version == SCHEMA_VERSION
                          else expected.get("mtime_ns"))
        if version not in (1, SCHEMA_VERSION) or _hash(identity) != self.fingerprint:
            raise ValueError("Invalid or unsupported token manifest")
        self.database = self.directory / expected["file"]
        stat = self.database.stat()
        if stat.st_size != expected["size"] or (
                stat.st_mtime_ns != original_mtime
                and _hash_after_move(self.database, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != expected["sha256"]):
            raise ValueError("Prepared token database changed since manifest creation")
        self._length = self.manifest["counts"][self.split + "_records"]
        self._connection: sqlite3.Connection | None = None
        self._pid: int | None = None

    def __len__(self) -> int:
        return self._length

    def _connect(self) -> sqlite3.Connection:
        if self._connection is None or self._pid != os.getpid():
            self.close()
            self._connection = sqlite3.connect(self.database.as_uri() + "?mode=ro&immutable=1", uri=True)
            self._pid = os.getpid()
        return self._connection

    def __getitem__(self, index: int) -> TokenRecord:
        if index < 0:
            index += self._length
        if not 0 <= index < self._length:
            raise IndexError(index)
        result = self._connect().execute(
            "SELECT records.payload FROM sample_index JOIN records ON records.id=sample_index.record_id "
            "WHERE sample_index.split=? AND sample_index.position=?", (self.split, index),
        ).fetchone()
        if result is None:
            raise RuntimeError("Prepared token index is incomplete")
        return TokenRecord(**json.loads(zlib.decompress(result[0])))

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
        self._connection = None
        self._pid = None

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state.update(_connection=None, _pid=None)
        return state


def main(argv: list[str] | None = None) -> None:
    from ..models.profiles import resolve_snapshot, load_tokenizer
    from .config import add_data_options, data_config

    parser = argparse.ArgumentParser(description="Tokenize conversations and build the train and validation splits.")
    add_data_options(parser)
    parser.add_argument("--input", required=True, help="Conversation JSONL file")
    parser.add_argument("--output", help="New token directory (overrides YAML data_dir)")
    parser.add_argument("--max-seq-length", type=int, help="Override the recipe's training sequence length")
    parser.add_argument("--val-fraction", type=float, default=0.01)
    args = parser.parse_args(argv)
    config = data_config(args)
    output = args.output or config.data_dir
    if output is None:
        parser.error("Set --output or data_dir in the training YAML")
    path = resolve_snapshot(config.profile, config.target_path, tokenizer_only=True)
    tokenizer = load_tokenizer(config.profile, path)
    manifest = prepare_dataset(args.input, output, tokenizer, config.target_revision,
                               config.max_seq_length, args.val_fraction, config.seed)
    print(json.dumps({"output": str(Path(output).resolve()),
                      "counts": manifest["counts"]}, indent=2))


if __name__ == "__main__":
    main()
