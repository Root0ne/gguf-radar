"""Compares the chat template of a GGUF file with the template of the model it was converted from.

A converter copies the chat template unchanged, so any difference deserves a look. The check does
not depend on attack patterns. It never runs a template.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import urllib.error
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .hf_scanner import (
    ParsedHFTarget,
    list_repo_files,
    parse_hf_target,
    read_remote_gguf_metadata,
    read_repo_file,
)
from .parser import parse_gguf_file
from .template_ast import analyze_chat_template

DEFAULT_NAME = "default"
GGUF_TEMPLATE_KEY = "tokenizer.chat_template"
BASE_TEMPLATE_FILES = ("chat_template.jinja", "chat_template.json", "tokenizer_config.json")
MAX_TEMPLATE_FILE_BYTES = 4 * 1024 * 1024


class CompareError(Exception):
    """The comparison could not be made."""


@dataclass
class HubClient:
    """The three reads that a comparison makes on Hugging Face. Tests replace them."""

    list_files: Callable[[str, str], list[str]]
    read_text: Callable[[str, str, str], str | None]
    read_gguf_metadata: Callable[[str, str, str], dict[str, Any]]


def make_hub_client(token: str | None = None, timeout: int = 30) -> HubClient:
    def read_text(repo_id: str, filename: str, revision: str) -> str | None:
        try:
            raw = read_repo_file(repo_id, filename, revision, token, timeout, MAX_TEMPLATE_FILE_BYTES)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise
        return raw.decode("utf-8", errors="replace")

    return HubClient(
        list_files=lambda repo, rev: list_repo_files(repo, rev, token, timeout),
        read_text=read_text,
        read_gguf_metadata=lambda repo, fn, rev: read_remote_gguf_metadata(repo, fn, rev, token, timeout),
    )


@dataclass
class BaseChoice:
    """The original model, and how it was chosen."""

    repo_id: str | None = None
    revision: str = "main"
    local_path: str | None = None
    origin: str = ""  # option | source | parent
    key: str | None = None  # the GGUF key that named the repository
    reason: str = ""


@dataclass
class TemplateComparison:
    name: str
    status: str  # IDENTICAL | DIFFERENT | ONLY_IN_TARGET | ONLY_IN_BASE
    exact: bool = False  # the text is the same before normalizing
    base_sha256: str = ""
    target_sha256: str = ""
    diff: list[str] = field(default_factory=list)
    base_findings: list[dict[str, str]] = field(default_factory=list)
    target_findings: list[dict[str, str]] = field(default_factory=list)
    findings_only_in_target: list[dict[str, str]] = field(default_factory=list)


@dataclass
class GroupResult:
    """Files that carry the same templates and are compared with the same base."""

    files: list[str]
    result: str = "IDENTICAL"  # IDENTICAL | DIFFERENT | ERROR
    base: BaseChoice | None = None
    base_template_source: str = ""
    comparisons: list[TemplateComparison] = field(default_factory=list)
    error: str | None = None


@dataclass
class CompareResult:
    target: str
    result: str = "IDENTICAL"
    groups: list[GroupResult] = field(default_factory=list)
    skipped_files: list[str] = field(default_factory=list)
    error: str | None = None


def normalize_template(text: str) -> str:
    """The only differences that are treated as equal: the line ending style, and one newline
    at the end of the text. Everything else counts."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text[:-1] if text.endswith("\n") else text


def templates_from_gguf_metadata(kv: dict[str, Any]) -> dict[str, str]:
    """The chat templates in GGUF metadata. The key `tokenizer.chat_template` holds the
    default template and `tokenizer.chat_template.<name>` holds a named one."""
    out: dict[str, str] = {}
    for key, value in kv.items():
        if not isinstance(value, str):
            continue
        if key == GGUF_TEMPLATE_KEY:
            out[DEFAULT_NAME] = value
        elif key.startswith(GGUF_TEMPLATE_KEY + "."):
            out[key[len(GGUF_TEMPLATE_KEY) + 1:]] = value
    return {k: v for k, v in out.items() if v.strip()}


def templates_from_config_text(name: str, text: str) -> dict[str, str]:
    """The chat templates in `chat_template.jinja`, `chat_template.json` or
    `tokenizer_config.json`. A list of named templates becomes a mapping."""
    if name.endswith(".jinja"):
        return {DEFAULT_NAME: text} if text.strip() else {}
    cfg = json.loads(text)
    tmpl = cfg.get("chat_template") if isinstance(cfg, dict) else None
    if isinstance(tmpl, str):
        return {DEFAULT_NAME: tmpl} if tmpl.strip() else {}
    if isinstance(tmpl, dict):
        tmpl = [{"name": k, "template": v} for k, v in tmpl.items()]
    out: dict[str, str] = {}
    if isinstance(tmpl, list):
        for item in tmpl:
            if isinstance(item, dict) and isinstance(item.get("name"), str) and isinstance(item.get("template"), str):
                if item["template"].strip():
                    out[item["name"]] = item["template"]
    return out


def read_target_metadata_local(path: Path) -> dict[str, Any]:
    rep = parse_gguf_file(path, inspect_slack=False, inspect_dead_blocks=False)
    return rep.get_kv_dict_last_wins()


def _hf_repo_from_value(value: Any) -> ParsedHFTarget | None:
    if not isinstance(value, str) or not value.strip():
        return None
    v = value.strip()
    if "://" in v:
        parsed = urllib.parse.urlparse(v)
        if (parsed.hostname or "").lower() not in ("huggingface.co", "www.huggingface.co", "hf.co", "www.hf.co"):
            return None
    try:
        parsed_target = parse_hf_target(v)
    except ValueError:
        return None
    return parsed_target if parsed_target and not parsed_target.filename else None


def find_base(kv: dict[str, Any]) -> BaseChoice | None:
    """Finds the original model from the GGUF metadata, or returns None.

    The keys under `general.source` name the repository that the file was converted from. They
    are rare. The keys under `general.base_model.0` name the parent of the model, for example the
    pretrained model of an instruction-tuned one, so the template there can differ legitimately.
    A name together with an organization is not used, because the name is written in a form that
    is not the repository name.
    """
    for key in ("general.source.huggingface.repository", "general.source.url", "general.source.repo_url"):
        target = _hf_repo_from_value(kv.get(key))
        if target:
            return BaseChoice(
                repo_id=target.repo_id,
                revision=target.revision,
                origin="source",
                key=key,
                reason=f"The file names the repository it was converted from in {key}.",
            )
    count = kv.get("general.base_model.count")
    if isinstance(count, int) and count > 1:
        return None
    key = "general.base_model.0.repo_url"
    target = _hf_repo_from_value(kv.get(key))
    if target:
        return BaseChoice(
            repo_id=target.repo_id,
            revision=target.revision,
            origin="parent",
            key=key,
            reason=(
                f"The file names its parent model in {key}. This is the model that the converted "
                "model was trained from, not always the model that was converted, so its template "
                "can differ without any harm. Use --base to name the original model."
            ),
        )
    return None


def parse_base_option(value: str) -> BaseChoice:
    """Reads the `--base` option: a local file with the template text, or a Hugging Face repository."""
    p = Path(value)
    if p.is_file():
        return BaseChoice(local_path=str(p), origin="option", reason="The base was given with --base as a local file.")
    try:
        target = parse_hf_target(value)
    except ValueError as exc:
        raise CompareError(str(exc)) from exc
    if target is None or target.filename:
        raise CompareError(
            f"--base must be a local file or a Hugging Face repository, not a file in a repository: {value}"
        )
    return BaseChoice(
        repo_id=target.repo_id,
        revision=target.revision,
        origin="option",
        reason="The base was given with --base.",
    )


def load_base_templates(base: BaseChoice, hub: HubClient) -> tuple[dict[str, str], str]:
    """Reads the templates of the base the way the Transformers library does: `chat_template.jinja`
    first, then `chat_template.json`, then the `chat_template` key of `tokenizer_config.json`.
    Returns the templates and the name of the file that held them."""
    if base.local_path:
        try:
            text = Path(base.local_path).read_text(encoding="utf-8", newline="")
        except (OSError, UnicodeDecodeError) as exc:
            raise CompareError(f"Cannot read the base file {base.local_path}: {exc}") from exc
        if not text.strip():
            raise CompareError(f"The base file {base.local_path} is empty.")
        return {DEFAULT_NAME: text}, base.local_path
    assert base.repo_id is not None
    for filename in BASE_TEMPLATE_FILES:
        try:
            text = hub.read_text(base.repo_id, filename, base.revision)
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise CompareError(
                    f"HTTP {exc.code}: the base repository {base.repo_id} is gated or private "
                    "(supply --token or HF_TOKEN)."
                ) from exc
            raise CompareError(f"HTTP {exc.code} while reading {filename} of {base.repo_id}: {exc.reason}") from exc
        except OSError as exc:
            raise CompareError(f"Cannot read {filename} of {base.repo_id}: {exc}") from exc
        if text is None:
            continue
        try:
            templates = templates_from_config_text(filename, text)
        except ValueError as exc:
            raise CompareError(f"{filename} of {base.repo_id} is not valid JSON: {exc}") from exc
        if templates:
            return templates, f"{base.repo_id}/{filename}"
    raise CompareError(
        f"The base repository {base.repo_id} holds no chat template in "
        f"{', '.join(BASE_TEMPLATE_FILES)}. Name another one with --base."
    )


def _finding_dicts(template: str) -> list[dict[str, str]]:
    rep = analyze_chat_template(template)
    return [
        {"severity": f.severity, "category": f.category, "description": f.description, "snippet": f.snippet}
        for f in rep.findings
    ]


def _finding_key(f: dict[str, str]) -> tuple[str, str, str]:
    return f["severity"], f["category"], f["description"]


def compare_templates(base: dict[str, str], target: dict[str, str]) -> list[TemplateComparison]:
    """Compares two sets of named templates. A template is equal when the text is the same after
    `normalize_template`."""
    out: list[TemplateComparison] = []
    names = [n for n in (*base, *target) if n in base or n in target]
    for name in dict.fromkeys(names):
        b, t = base.get(name), target.get(name)
        cmp = TemplateComparison(
            name=name,
            status="IDENTICAL",
            base_sha256=hashlib.sha256(b.encode("utf-8", errors="replace")).hexdigest() if b is not None else "",
            target_sha256=hashlib.sha256(t.encode("utf-8", errors="replace")).hexdigest() if t is not None else "",
        )
        if b is not None and t is not None and normalize_template(b) == normalize_template(t):
            cmp.exact = b == t
            out.append(cmp)
            continue
        cmp.status = "ONLY_IN_TARGET" if b is None else "ONLY_IN_BASE" if t is None else "DIFFERENT"
        cmp.diff = list(
            difflib.unified_diff(
                (b or "").splitlines(keepends=False),
                (t or "").splitlines(keepends=False),
                fromfile=f"base:{name}",
                tofile=f"target:{name}",
                lineterm="",
            )
        )
        cmp.base_findings = _finding_dicts(b) if b else []
        cmp.target_findings = _finding_dicts(t) if t else []
        base_keys = {_finding_key(f) for f in cmp.base_findings}
        cmp.findings_only_in_target = [f for f in cmp.target_findings if _finding_key(f) not in base_keys]
        out.append(cmp)
    return out


def _target_files(
    target: str, hub: HubClient, max_files: int
) -> tuple[list[tuple[str, Callable[[], dict[str, Any]]]], list[str]]:
    """The GGUF files to compare: a name and a reader of the metadata for each, and the names of
    the files that were left out because of `max_files`."""
    try:
        parsed = parse_hf_target(target)
    except ValueError as exc:
        raise CompareError(str(exc)) from exc
    if parsed is None:
        p = Path(target)
        if not p.is_file():
            raise CompareError(f"Not a local file and not a Hugging Face address: {target}")
        return [(str(p), lambda: read_target_metadata_local(p))], []

    def reader(repo: str, filename: str, rev: str) -> Callable[[], dict[str, Any]]:
        return lambda: hub.read_gguf_metadata(repo, filename, rev)

    if parsed.filename:
        if not parsed.filename.lower().endswith(".gguf"):
            raise CompareError(f"The target must be a GGUF file or a repository with GGUF files: {parsed.filename}")
        names = [parsed.filename]
    else:
        try:
            files = hub.list_files(parsed.repo_id, parsed.revision)
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise CompareError(
                    f"HTTP {exc.code}: {parsed.repo_id} is gated or private (supply --token or HF_TOKEN)."
                ) from exc
            raise CompareError(f"Hugging Face API error HTTP {exc.code}: {exc.reason}") from exc
        except OSError as exc:
            raise CompareError(f"Failed to query Hugging Face API: {exc}") from exc
        names = [f for f in files if f.lower().endswith(".gguf") and "-00002-of-" not in f.lower()
                 and "-00003-of-" not in f.lower()]
        if not names:
            names = [f for f in files if f.lower().endswith(".gguf")]
        if not names:
            raise CompareError(f"No .gguf files found in {parsed.repo_id}.")
    kept, skipped = names[:max_files], names[max_files:]
    return [(f"{parsed.repo_id}/{n}", reader(parsed.repo_id, n, parsed.revision)) for n in kept], [
        f"{parsed.repo_id}/{n}" for n in skipped
    ]


def compare_target(
    target: str,
    base_option: str | None,
    hub: HubClient,
    max_files: int = 20,
) -> CompareResult:
    """Compares the chat templates of a GGUF file, or of the GGUF files of a repository, with
    the original model. Files with the same templates and the same base are compared once."""
    res = CompareResult(target=target)
    try:
        explicit = parse_base_option(base_option) if base_option else None
        files, res.skipped_files = _target_files(target, hub, max_files)
    except CompareError as exc:
        res.result, res.error = "ERROR", str(exc)
        return res

    # Group by the templates and the base, so that each distinct pair is compared once.
    groups: dict[tuple, GroupResult] = {}
    pending: dict[tuple, dict[str, str]] = {}
    failed: dict[str, GroupResult] = {}

    def fail(name: str, message: str) -> None:
        if message not in failed:
            failed[message] = GroupResult(files=[], result="ERROR", error=message)
        failed[message].files.append(name)

    for name, read_meta in files:
        try:
            kv = read_meta()
        except urllib.error.HTTPError as exc:
            hint = " (supply --token or HF_TOKEN)" if exc.code in (401, 403) else ""
            fail(name, f"HTTP {exc.code}: {exc.reason}{hint}")
            continue
        except Exception as exc:
            fail(name, f"Cannot read the metadata: {exc}")
            continue
        templates = templates_from_gguf_metadata(kv)
        base = explicit or find_base(kv)
        if base is None:
            fail(name, (
                "The file does not name the model it was converted from. "
                "Name the original model with --base, as a Hugging Face repository or a local template file."
            ))
            continue
        key = (base.repo_id, base.revision, base.local_path,
               tuple(sorted((n, hashlib.sha256(t.encode("utf-8", errors="replace")).hexdigest())
                            for n, t in templates.items())))
        if key not in groups:
            groups[key] = GroupResult(files=[], base=base)
            pending[key] = templates
        groups[key].files.append(name)

    base_cache: dict[tuple, tuple[dict[str, str], str] | CompareError] = {}
    for key, group in groups.items():
        assert group.base is not None
        bkey = key[:3]
        if bkey not in base_cache:
            try:
                base_cache[bkey] = load_base_templates(group.base, hub)
            except CompareError as exc:
                base_cache[bkey] = exc
        loaded = base_cache[bkey]
        if isinstance(loaded, CompareError):
            group.result, group.error = "ERROR", str(loaded)
        else:
            base_templates, group.base_template_source = loaded
            group.comparisons = compare_templates(base_templates, pending[key])
            differs = any(c.status != "IDENTICAL" for c in group.comparisons)
            group.result = "DIFFERENT" if differs else "IDENTICAL"
        res.groups.append(group)
    res.groups.extend(failed.values())

    results = {g.result for g in res.groups}
    res.result = "DIFFERENT" if "DIFFERENT" in results else "ERROR" if "ERROR" in results else "IDENTICAL"
    return res
