"""Extracts the chat templates of a GGUF file as plain text, without running them.

Only the metadata of the file is read. For a local file, the tensors are not inspected. For a file on
Hugging Face, only the header is fetched with Range requests. Each template is written with the same
bytes that the file stores, so that it can be read, compared or diffed with other tools.
"""

from __future__ import annotations

import hashlib
import re
import struct
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .hf_scanner import (
    CHAT_TEMPLATE_KEY,
    MAX_NAMED_TEMPLATES,
    PRIORITY_KEYS,
    gguf_template_texts,
    list_repo_files,
    parse_hf_target,
    read_remote_gguf_header,
)
from .parser import GGUFValueType, parse_gguf_file

# A crafted file can hold a very long template name. The part of a file name that is taken from it
# is cut to this length.
MAX_NAME_IN_FILE = 64
_FIRST_SHARD = re.compile(r"-0*1-of-\d+\.gguf$", re.I)
_SHARD_SUFFIX = re.compile(r"-\d+-of-\d+$", re.I)
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9_-]+")
# Windows keeps these names for devices, with any extension. The list is fixed by the system.
_WINDOWS_DEVICE_NAME = re.compile(r"^(con|prn|aux|nul|com[0-9]|lpt[0-9])$", re.I)


@dataclass
class ExtractedTemplates:
    """The chat templates of one GGUF file, by metadata key, default template first."""

    source: str
    templates: dict[str, str] = field(default_factory=dict)
    # The bytes of each template as the file stores them. `templates` holds the same text decoded as
    # UTF-8, where a byte sequence that is not valid UTF-8 becomes U+FFFD.
    raw: dict[str, bytes] = field(default_factory=dict)
    # Keys of named templates that were left out because the file holds more than the limit.
    skipped: list[str] = field(default_factory=list)
    # Other GGUF files of the same repository that were not read. Their templates can differ.
    other_files: list[str] = field(default_factory=list)
    is_remote: bool = False

    def data(self, key: str) -> bytes:
        """The bytes to write for the template under `key`."""
        if key in self.raw:
            return self.raw[key]
        return self.templates[key].encode("utf-8", errors="replace")

    def is_valid_utf8(self, key: str) -> bool:
        try:
            self.data(key).decode("utf-8")
        except UnicodeDecodeError:
            return False
        return True


def _pick_gguf(names: list[str]) -> tuple[str, list[str]]:
    """Picks the GGUF file of a repository to read. The metadata of a split model is in its first shard,
    so a first shard comes before other files. Returns the file and the other GGUF files."""
    ggufs = sorted(n for n in names if n.lower().endswith(".gguf"))
    if not ggufs:
        raise ValueError("the repository holds no .gguf file")
    # A later shard of a split model holds no metadata of its own and is not a candidate.
    candidates = [n for n in ggufs if _FIRST_SHARD.search(n) or not re.search(r"-\d+-of-\d+\.gguf$", n, re.I)]
    chosen = (candidates or ggufs)[0]
    others = [n for n in candidates if n != chosen]
    return chosen, others


def _raw_string_value(read_at: Callable[[int, int], bytes], entry: Any) -> bytes | None:
    """The bytes of a string value as the file stores them, or None when they cannot be read.

    A metadata entry is the key (a length of 8 bytes and the key bytes), the value type (4 bytes) and,
    for a string, a length of 8 bytes and the string bytes."""
    if entry.value_type != int(GGUFValueType.STRING):
        return None
    head = read_at(entry.start_offset, 8)
    if len(head) != 8:
        return None
    pos = entry.start_offset + 8 + struct.unpack("<Q", head)[0] + 4
    head = read_at(pos, 8)
    if len(head) != 8:
        return None
    length = struct.unpack("<Q", head)[0]
    if pos + 8 + length != entry.end_offset:
        return None
    data = read_at(pos + 8, length)
    return data if len(data) == length else None


def _collect(
    source: str,
    rep: Any,
    read_at: Callable[[int, int], bytes],
    max_named: int | None,
) -> ExtractedTemplates:
    """Takes the templates out of a parsed header. When a key appears twice, the last value wins."""
    texts = gguf_template_texts(rep.get_kv_dict_last_wins())
    last = {kv.key: kv for kv in rep.kv_entries}
    out = ExtractedTemplates(source=source)
    named = 0
    for key, text in texts.items():
        if key not in PRIORITY_KEYS:
            named += 1
            if max_named is not None and named > max_named:
                out.skipped.append(key)
                continue
        out.templates[key] = text
        raw = _raw_string_value(read_at, last[key])
        if raw is not None:
            out.raw[key] = raw
    return out


def extract(
    target: str,
    token: str | None = None,
    timeout: int = 30,
    max_named: int | None = MAX_NAMED_TEMPLATES,
) -> ExtractedTemplates:
    """Reads the chat templates of a local `.gguf` file or of a GGUF file on Hugging Face.

    `target` is a path, a Hugging Face URL of a file, or a repository (`owner/name` or its URL). For a
    repository, the first GGUF file in name order is read, a first shard before other files, and the
    other GGUF files are listed in `other_files`. When a metadata key appears twice, the last value wins,
    as in the rest of GGUF Radar.

    A crafted file can hold thousands of named templates. Besides the default template and `tool_use`,
    at most `max_named` named templates are returned, and the keys of the others are listed in
    `skipped`. Pass None to get all of them.
    """
    hf = parse_hf_target(target)
    if hf is None:
        rep = parse_gguf_file(target, inspect_slack=False, inspect_dead_blocks=False)
        with open(target, "rb") as fh:

            def read_at(offset: int, size: int) -> bytes:
                fh.seek(offset)
                return fh.read(size)

            return _collect(str(target), rep, read_at, max_named)

    filename = hf.filename
    others: list[str] = []
    if filename is None:
        filename, others = _pick_gguf(list_repo_files(hf.repo_id, hf.revision, token=token, timeout=timeout))
    elif not filename.lower().endswith(".gguf"):
        raise ValueError(f"{filename} is not a .gguf file")
    rep, buf = read_remote_gguf_header(hf.repo_id, filename, hf.revision, token=token, timeout=timeout)
    out = _collect(
        f"{hf.repo_id}/{filename}@{hf.revision}",
        rep,
        lambda offset, size: buf[offset : offset + size],
        max_named,
    )
    out.other_files = others
    out.is_remote = True
    return out


def _not_a_device_name(name: str) -> str:
    """Windows opens a device, not a file, for names such as `CON.txt`. Such a name gets `_` in front."""
    return "_" + name if _WINDOWS_DEVICE_NAME.match(name.split(".", 1)[0]) else name


def default_output_path(extracted: ExtractedTemplates, folder: str | Path = ".") -> Path:
    """The file for the default template when no output is given: `<model>.chat_template.txt` in `folder`.

    The model name is the GGUF file name without `.gguf` and without a shard suffix such as
    `-00001-of-00008`. A name from Hugging Face is not trusted, so only letters, digits, `.`, `_` and `-`
    are kept, and the file stays in `folder`."""
    name = extracted.source.rsplit("@", 1)[0] if extracted.is_remote else extracted.source
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    if name.lower().endswith(".gguf"):
        name = name[:-5]
    name = _SHARD_SUFFIX.sub("", name)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")[: MAX_NAME_IN_FILE * 2] or "model"
    return Path(folder) / f"{_not_a_device_name(safe)}.chat_template.txt"


def template_output_path(base: Path, key: str) -> Path:
    """The file for the template under `key`. The default template goes to `base`. A named template goes
    next to it, as `chat_template.tool_use.txt` for `chat_template.txt`. The name comes from the model
    file, so only letters, digits, `_` and `-` are kept, and the file stays in the folder of `base`."""
    if key == CHAT_TEMPLATE_KEY:
        return base
    name = key[len(CHAT_TEMPLATE_KEY) + 1 :] if key.startswith(CHAT_TEMPLATE_KEY + ".") else key
    safe = _UNSAFE_NAME_CHARS.sub("_", name).strip("_")[:MAX_NAME_IN_FILE] or "unnamed"
    # Two names can map to the same safe name, so a short hash of the real key keeps them apart.
    if safe != name:
        safe += "-" + hashlib.sha256(key.encode("utf-8", errors="replace")).hexdigest()[:8]
    suffix = base.suffix or ".txt"
    stem = base.name[: -len(base.suffix)] if base.suffix else base.name
    return base.with_name(f"{stem}.{safe}{suffix}")


def write_templates(
    extracted: ExtractedTemplates,
    base: str | Path,
    overwrite: bool = False,
) -> list[tuple[str, Path, str]]:
    """Writes every template with the bytes that the file stores. Returns (key, path, sha256) for each
    file written.

    A file that exists is not replaced unless `overwrite` is true. The check is made for all files before
    the first one is written, so a FileExistsError means that nothing was written."""
    base_p = Path(base)
    plan = [(key, template_output_path(base_p, key)) for key in extracted.templates]
    if not overwrite:
        for _, out in plan:
            if out.exists() or out.is_symlink():
                raise FileExistsError(str(out))
    base_p.parent.mkdir(parents=True, exist_ok=True)
    written: list[tuple[str, Path, str]] = []
    for key, out in plan:
        data = extracted.data(key)
        # Mode "x" fails when the file appeared after the check above.
        with open(out, "wb" if overwrite else "xb") as fh:
            fh.write(data)
        written.append((key, out, hashlib.sha256(data).hexdigest()))
    return written
