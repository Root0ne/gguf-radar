"""Extracts the chat templates of a GGUF file as plain text, without running them.

Only the metadata of the file is read. For a local file, the tensors are not inspected. For a file on
Hugging Face, only the header is fetched with Range requests. The text of each template is written
exactly as the file stores it, so that it can be read, compared or diffed with other tools.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .hf_scanner import (
    CHAT_TEMPLATE_KEY,
    gguf_template_texts,
    list_repo_files,
    parse_hf_target,
    read_remote_gguf_metadata,
)
from .parser import parse_gguf_file

# A crafted file can hold a very long template name. The part of a file name that is taken from it
# is cut to this length.
MAX_NAME_IN_FILE = 64
_FIRST_SHARD = re.compile(r"-0*1-of-\d+\.gguf$", re.I)
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9_-]+")


@dataclass
class ExtractedTemplates:
    """The chat templates of one GGUF file, by metadata key, default template first."""

    source: str
    templates: dict[str, str] = field(default_factory=dict)
    # Other GGUF files of the same repository that were not read. Their templates can differ.
    other_files: list[str] = field(default_factory=list)
    is_remote: bool = False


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


def extract(
    target: str,
    token: str | None = None,
    timeout: int = 30,
) -> ExtractedTemplates:
    """Reads the chat templates of a local `.gguf` file or of a GGUF file on Hugging Face.

    `target` is a path, a Hugging Face URL of a file, or a repository (`owner/name` or its URL). For a
    repository, the first GGUF file in name order is read, a first shard before other files, and the
    other GGUF files are listed in `other_files`. When a metadata key appears twice, the last value wins,
    as in the rest of GGUF Radar.
    """
    hf = parse_hf_target(target)
    if hf is None:
        rep = parse_gguf_file(target, inspect_slack=False, inspect_dead_blocks=False)
        kv: dict[str, Any] = rep.get_kv_dict_last_wins()
        return ExtractedTemplates(source=str(target), templates=gguf_template_texts(kv))

    filename = hf.filename
    others: list[str] = []
    if filename is None:
        filename, others = _pick_gguf(list_repo_files(hf.repo_id, hf.revision, token=token, timeout=timeout))
    elif not filename.lower().endswith(".gguf"):
        raise ValueError(f"{filename} is not a .gguf file")
    kv = read_remote_gguf_metadata(hf.repo_id, filename, hf.revision, token=token, timeout=timeout)
    return ExtractedTemplates(
        source=f"{hf.repo_id}/{filename}@{hf.revision}",
        templates=gguf_template_texts(kv),
        other_files=others,
        is_remote=True,
    )


_SHARD_SUFFIX = re.compile(r"-\d+-of-\d+$", re.I)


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
    return Path(folder) / f"{safe}.chat_template.txt"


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


def write_templates(extracted: ExtractedTemplates, base: str | Path) -> list[tuple[str, Path, str]]:
    """Writes every template as UTF-8 text, exactly as the file stores it. Returns (key, path, sha256)
    for each file written."""
    base_p = Path(base)
    base_p.parent.mkdir(parents=True, exist_ok=True)
    written: list[tuple[str, Path, str]] = []
    for key, text in extracted.templates.items():
        out = template_output_path(base_p, key)
        data = text.encode("utf-8", errors="surrogateescape")
        # Bytes, not text mode, so that line ends are written as the file stores them on every system.
        out.write_bytes(data)
        written.append((key, out, hashlib.sha256(data).hexdigest()))
    return written
