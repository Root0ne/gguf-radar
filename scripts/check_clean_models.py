#!/usr/bin/env python3
"""Scans a fixed list of clean public models and fails if any of them has a finding.

Two lists are used. The remote list holds Hugging Face repositories, each pinned to a commit. They are
scanned without a download, so only the start and the end of each GGUF file is read. The file list holds
single GGUF files. They are downloaded completely, checked against a SHA-256 hash and scanned as local
files, which runs the zero-scale block check on every tensor.

The exit code is 0 if no target has a finding, 1 if one has a finding or cannot be read. A downloaded file
must be CLEAN. A repository that is scanned without a download is INCOMPLETE, because its weights are not read.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from gguf_radar.cli import _fmt_bytes, _print_file_result
from gguf_radar.hf_scanner import (
    USER_AGENT,
    FileScanResult,
    RemoteTargetResult,
    load_target_list,
    scan_local_gguf,
    scan_targets,
)

HERE = Path(__file__).resolve().parent
DEFAULT_REMOTE_LIST = HERE / "clean_models_remote.txt"
DEFAULT_FILE_LIST = HERE / "clean_models_files.txt"
DEFAULT_CACHE_DIR = Path(tempfile.gettempdir()) / "gguf-radar-clean-models"

DOWNLOAD_ATTEMPTS = 3
REMOTE_ATTEMPTS = 3
CHUNK = 1024 * 1024


@dataclass(frozen=True)
class ModelFile:
    sha256: str
    size: int
    repo: str
    commit: str
    filename: str

    @property
    def url(self) -> str:
        quoted = "/".join(urllib.parse.quote(p, safe="") for p in self.filename.split("/"))
        return f"https://huggingface.co/{self.repo}/resolve/{self.commit}/{quoted}"

    @property
    def label(self) -> str:
        return f"{self.repo}@{self.commit[:12]}:{self.filename}"


def parse_file_list(path: str | Path) -> list[ModelFile]:
    """Reads the file list. Each line holds the SHA-256, the size, the repository, the commit and the file name."""
    out: list[ModelFile] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            parts = text.split()
            if len(parts) != 5:
                raise ValueError(f"{path}:{lineno}: expected 5 columns, found {len(parts)}")
            sha256, size, repo, commit, filename = parts
            if len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
                raise ValueError(f"{path}:{lineno}: the SHA-256 must be 64 lowercase hex digits")
            if not size.isdigit():
                raise ValueError(f"{path}:{lineno}: the size must be a number of bytes")
            if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
                raise ValueError(f"{path}:{lineno}: the commit must be a full 40 digit hash")
            if repo.count("/") != 1:
                raise ValueError(f"{path}:{lineno}: the repository must look like owner/name")
            out.append(ModelFile(sha256, int(size), repo, commit, filename))
    return out


def sha256_of(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _download(item: ModelFile, dest: Path) -> None:
    """Downloads one file over HTTPS into `dest` and checks its hash. `dest` appears only if the hash matches."""
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(item.url, headers={"User-Agent": USER_AGENT})
    h = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=60) as resp, part.open("wb") as out:
        while chunk := resp.read(CHUNK):
            h.update(chunk)
            out.write(chunk)
    if h.hexdigest() != item.sha256:
        part.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 mismatch: expected {item.sha256}, got {h.hexdigest()}")
    part.replace(dest)


def fetch(item: ModelFile, cache_dir: Path) -> tuple[Path, int]:
    """Returns the local path of the file and the number of bytes downloaded. A cached file with the right hash is reused."""
    dest = cache_dir / item.sha256 / Path(item.filename).name
    if dest.is_file() and dest.stat().st_size == item.size and sha256_of(dest) == item.sha256:
        return dest, 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    last: Exception | None = None
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            _download(item, dest)
            return dest, item.size
        except ValueError:
            raise
        except Exception as exc:
            last = exc
            if attempt < DOWNLOAD_ATTEMPTS:
                time.sleep(5 * attempt)
    raise RuntimeError(f"download failed after {DOWNLOAD_ATTEMPTS} attempts: {last}")


def _report_failure(files: list[FileScanResult], note: str | None) -> None:
    if note:
        print(f"      Note: {note}")
    for f in files:
        if f.verdict not in ("CLEAN", "INCOMPLETE") or f.error:
            _print_file_result(f, color=False)


def check_remote(targets: list[str], workers: int, timeout: int) -> tuple[list[str], list[str]]:
    """Scans the pinned repositories. Returns the labels of the clean targets and of the failed ones."""
    done: dict[str, RemoteTargetResult] = {}
    pending = list(targets)
    for attempt in range(1, REMOTE_ATTEMPTS + 1):
        results = scan_targets(pending, workers=workers, timeout=timeout)
        retry = []
        for t, r in zip(pending, results, strict=True):
            # An ERROR verdict is a network or API problem. Try it again, because it may be short lived.
            if r.verdict == "ERROR" and attempt < REMOTE_ATTEMPTS:
                retry.append(t)
            else:
                done[t] = r
        pending = retry
        if not pending:
            break
        time.sleep(10 * attempt)

    ok: list[str] = []
    bad: list[str] = []
    for t in targets:
        r = done[t]
        files = [f for f in r.files if f.source_type == "hf_gguf"]
        # A scan without a download does not read the weights, so its result without a finding is INCOMPLETE.
        failed = r.verdict not in ("CLEAN", "INCOMPLETE") or not files
        print(f"[{'FAIL' if failed else 'OK'}] {r.verdict:<10} remote {t} ({len(files)} GGUF file(s))")
        if failed:
            _report_failure(r.files, r.error or ("no GGUF file was scanned" if not files else None))
            bad.append(t)
        else:
            ok.append(t)
    return ok, bad


def check_files(items: list[ModelFile], cache_dir: Path) -> tuple[list[str], list[str], int]:
    """Downloads and scans the single files. Returns the clean labels, the failed labels and the bytes downloaded."""
    ok: list[str] = []
    bad: list[str] = []
    downloaded = 0
    for item in items:
        t0 = time.monotonic()
        try:
            path, nbytes = fetch(item, cache_dir)
        except Exception as exc:
            print(f"[FAIL] {'ERROR':<10} file   {item.label}")
            print(f"      Error: {exc}")
            bad.append(item.label)
            continue
        downloaded += nbytes
        res = scan_local_gguf(path)
        elapsed = time.monotonic() - t0
        how = "downloaded" if nbytes else "cached"
        failed = res.verdict != "CLEAN"
        print(
            f"[{'FAIL' if failed else 'OK'}] {res.verdict:<10} file   {item.label} "
            f"({_fmt_bytes(item.size)}, {how}, {elapsed:.1f}s)"
        )
        if failed:
            _report_failure([res], res.error)
            bad.append(item.label)
        else:
            ok.append(item.label)
    return ok, bad, downloaded


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Scan known clean public models and fail if one is not CLEAN.")
    ap.add_argument("--remote-list", type=Path, default=DEFAULT_REMOTE_LIST, help="Pinned repositories to scan remotely.")
    ap.add_argument("--file-list", type=Path, default=DEFAULT_FILE_LIST, help="Single GGUF files to download and scan locally.")
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"Where downloaded files are kept. A file that is already there with the right hash is not downloaded again. "
        f"The default is {DEFAULT_CACHE_DIR}.",
    )
    ap.add_argument("--skip-remote", action="store_true", help="Do not scan the remote list.")
    ap.add_argument("--skip-files", action="store_true", help="Do not download and scan the file list.")
    ap.add_argument("--workers", type=int, default=2, help="How many repositories to scan at the same time. The default is 2.")
    ap.add_argument("--timeout", type=int, default=30, help="Seconds to wait for each request. The default is 30.")
    args = ap.parse_args(argv)

    start = time.monotonic()
    ok: list[str] = []
    bad: list[str] = []
    downloaded = 0

    if not args.skip_remote:
        targets = load_target_list(args.remote_list)
        print(f"Remote scan of {len(targets)} pinned repositories")
        r_ok, r_bad = check_remote(targets, args.workers, args.timeout)
        ok += r_ok
        bad += r_bad
        print()

    if not args.skip_files:
        items = parse_file_list(args.file_list)
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        print(f"Full scan of {len(items)} downloaded files, cache directory {args.cache_dir}")
        f_ok, f_bad, downloaded = check_files(items, args.cache_dir)
        ok += f_ok
        bad += f_bad
        print()

    print(
        f"Summary: {len(ok)} CLEAN, {len(bad)} failed, {_fmt_bytes(downloaded)} downloaded, "
        f"{time.monotonic() - start:.0f}s"
    )
    for label in bad:
        print(f"  Not CLEAN or not readable: {label}")
    return 1 if bad or not (ok or bad) else 0


if __name__ == "__main__":
    sys.exit(main())
