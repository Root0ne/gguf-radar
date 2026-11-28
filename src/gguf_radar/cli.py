"""Command-line interface for gguf-radar.

Supports:
- `gguf-radar scan <targets...>` for local `.gguf` files, local directories,
  single Hugging Face URLs/repo IDs, or batch target lists (`--list`), with or
  without a Hugging Face API token (`--token` / `HF_TOKEN`).
- `gguf-radar sanitize <input.gguf> -o <clean.gguf>` for lossless CDR canonicalization.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .cdr import sanitize_gguf_file
from .hf_scanner import (
    FileScanResult,
    RemoteTargetResult,
    load_target_list,
    resolve_hf_token,
    scan_targets,
)


def _supports_color() -> bool:
    return sys.stdout.isatty()


def _badge(verdict: str, color: bool) -> str:
    if not color:
        return f"[{verdict}]"
    palette = {
        "CLEAN": "\033[32m[CLEAN]\033[0m",
        "SUSPICIOUS": "\033[33m[SUSPICIOUS]\033[0m",
        "MALICIOUS": "\033[1;31m[MALICIOUS]\033[0m",
        "ERROR": "\033[35m[ERROR]\033[0m",
    }
    return palette.get(verdict, f"[{verdict}]")


def _fmt_bytes(n: int | None) -> str:
    if n is None:
        return "unknown"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:.2f} {unit}" if unit != "B" else f"{n} B"
        n /= 1000.0
    return f"{n:.2f} TB"


def _print_file_result(f: FileScanResult, color: bool) -> None:
    print(f"  {_badge(f.verdict, color)} {f.target}")
    if f.error:
        print(f"      Error: {f.error}")
        return
    meta_parts = []
    if f.gguf_version is not None:
        meta_parts.append(f"GGUF v{f.gguf_version}")
    if f.architecture:
        meta_parts.append(f"arch={f.architecture}")
    if f.file_size is not None:
        meta_parts.append(f"size={_fmt_bytes(f.file_size)}")
    if f.source_type == "hf_gguf":
        meta_parts.append(f"fetched={_fmt_bytes(f.bytes_inspected)}")
    if f.alignment is not None:
        meta_parts.append(f"alignment={f.alignment}B")
    if meta_parts:
        print(f"      Info: {', '.join(meta_parts)}")
    if f.overlay_bytes > 0:
        magic_str = f", magic={f.overlay_magic}" if f.overlay_magic else ""
        print(
            f"      Overlay: +{f.overlay_bytes:,} bytes past expected EOF "
            f"(entropy={f.overlay_entropy:.2f}{magic_str})"
        )
    if f.slack_nonzero_bytes > 0:
        print(f"      Alignment slack: {f.slack_nonzero_bytes:,} non-zero hidden bytes")
    if f.reference_verified:
        print(f"      Reference SHA-256 verified ({f.sha256[:16]}...): dead-block scoring skipped")
    if f.dead_block_stego_suspects > 0:
        print(
            f"      Dead blocks: STEGO-SUSPECT in {f.dead_block_stego_suspects} tensor(s) "
            f"(max TVD vs healthy weights={f.dead_block_tvd_max:.3f}, "
            f"{f.dead_block_payloads} block(s), {f.dead_block_bytes:,} byte(s))"
        )
    elif f.dead_block_payloads > 0:
        print(
            f"      Dead blocks: {f.dead_block_payloads} zero-scale block(s) carry "
            f"{f.dead_block_bytes:,} inert byte(s) whose distribution matches this "
            f"tensor's healthy weights (benign underflow, not stego)"
        )
    if f.neg_zero_scales > 0:
        print(f"      0x8000 negative-zero scales: {f.neg_zero_scales}")
    if f.template_findings:
        print(f"      Chat template findings (risk={f.template_risk_score}/100, sha256={f.template_sha256[:16]}...):")
        for tf in f.template_findings:
            print(f"        - [{tf.severity}] {tf.category}: {tf.description}")
    for anom in f.anomalies:
        if "Trailing EOF overlay" not in anom and "Dead-block" not in anom and "Non-zero hidden bytes" not in anom:
            print(f"      Anomaly: {anom}")


def _cmd_scan(args: argparse.Namespace) -> int:
    targets: list[str] = list(args.targets or [])
    if args.list:
        try:
            targets.extend(load_target_list(args.list))
        except Exception as exc:
            print(f"Error reading target list {args.list}: {exc}", file=sys.stderr)
            return 1

    if not targets:
        print("Error: supply at least one local path, Hugging Face URL/repo ID, or --list file.", file=sys.stderr)
        return 1

    token = None if args.no_token else resolve_hf_token(args.token)
    results: list[RemoteTargetResult] = scan_targets(
        targets,
        token=token,
        workers=args.workers,
        max_files_per_repo=args.max_files,
        timeout=args.timeout,
        reference_sha256=getattr(args, "reference_sha256", None),
    )

    payload = {
        "tool": "gguf-radar",
        "version": __version__,
        "authenticated": bool(token),
        "targets_scanned": len(results),
        "results": [asdict(r) for r in results],
    }

    if args.json:
        out_path = Path(args.json)
        if str(out_path) == "-":
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.json != "-":
        color = _supports_color() and not args.no_color
        for r in results:
            header = r.repo_id or r.target
            print(f"{_badge(r.verdict, color)} {header}")
            if r.error and not r.files:
                print(f"  Note: {r.error}")
            for f in r.files:
                _print_file_result(f, color)
            print()

        counts = {"MALICIOUS": 0, "SUSPICIOUS": 0, "CLEAN": 0, "ERROR": 0}
        for r in results:
            counts[r.verdict] = counts.get(r.verdict, 0) + 1
        auth_label = "authenticated" if token else "unauthenticated (public API)"
        print(
            f"Summary ({auth_label}): {len(results)} target(s) | "
            f"MALICIOUS={counts['MALICIOUS']} SUSPICIOUS={counts['SUSPICIOUS']} "
            f"CLEAN={counts['CLEAN']} ERROR={counts['ERROR']}"
        )
        if args.json:
            print(f"JSON report written to: {args.json}")

    if any(r.verdict in ("MALICIOUS", "SUSPICIOUS") for r in results):
        return 2
    if any(r.verdict == "ERROR" for r in results):
        return 1
    return 0


def _cmd_sanitize(args: argparse.Namespace) -> int:
    replace_tmpl: str | None = None
    if args.replace_template:
        replace_tmpl = Path(args.replace_template).read_text(encoding="utf-8")

    try:
        res = sanitize_gguf_file(
            args.input,
            args.output,
            keep_first_on_duplicate=not args.keep_last_duplicate,
            replace_template=replace_tmpl,
            strip_template=args.strip_template,
            canonicalize_dead_blocks=not getattr(args, "keep_dead_blocks", False),
            reference_sha256=getattr(args, "reference_sha256", None),
        )
    except Exception as exc:
        print(f"Sanitization failed: {exc}", file=sys.stderr)
        return 1

    if args.json:
        text = json.dumps(asdict(res), indent=2, ensure_ascii=False)
        if args.json == "-":
            print(text)
        else:
            Path(args.json).write_text(text + "\n", encoding="utf-8")
    else:
        print(f"Sanitized GGUF written to: {res.output_path}")
        print(f"  Input size:                 {_fmt_bytes(res.input_size)} ({res.input_size:,} B)")
        print(f"  Output size:                {_fmt_bytes(res.output_size)} ({res.output_size:,} B)")
        print(f"  Bytes reclaimed:            {res.bytes_reclaimed:,} B")
        print(f"  Original alignment:         {res.original_alignment} B -> 32 B")
        print(f"  Slack non-zero bytes wiped: {res.slack_nonzero_bytes_wiped:,} B")
        print(f"  EOF overlay bytes removed:  {res.eof_overlay_bytes_removed:,} B")
        print(f"  Dead blocks canonicalized:  {res.dead_blocks_canonicalized}")
        if res.dead_blocks_left_intact:
            print(f"  Dead blocks left intact:    {res.dead_blocks_left_intact} (benign zero-scale underflow)")
        if res.reference_verified:
            print(f"  Reference SHA-256 verified: yes (dead blocks preserved)")
        print(f"  0x8000 scales normalized:   {res.neg_zero_scales_normalized}")
        print(f"  Duplicate keys removed:     {res.duplicate_keys_removed}")
        print(f"  Chat template action:       {res.template_action}")
        print(f"  Zero weight distortion:     exact (max |dW| = 0.0)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="gguf-radar",
        description=(
            "Zero-execution GGUF supply-chain threat scanner and lossless Content Disarm & "
            "Reconstruction (CDR) toolkit for local files and Hugging Face models."
        ),
    )
    ap.add_argument("-V", "--version", action="version", version=f"gguf-radar {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    # `scan` subcommand
    p_scan = sub.add_parser(
        "scan",
        help="Scan local GGUF files/directories and/or Hugging Face model URLs (single or batch list).",
    )
    p_scan.add_argument(
        "targets",
        nargs="*",
        help="Local .gguf path(s), directory path(s), Hugging Face URL(s), or owner/repo ID(s).",
    )
    p_scan.add_argument(
        "-l",
        "--list",
        help="Path to a text file containing one Hugging Face URL, owner/repo ID, or local path per line.",
    )
    p_scan.add_argument(
        "-t",
        "--token",
        help="Optional Hugging Face API token (or set HF_TOKEN env var). Not required for public models.",
    )
    p_scan.add_argument(
        "--no-token",
        action="store_true",
        help="Force unauthenticated requests even if HF_TOKEN is set in the environment.",
    )
    p_scan.add_argument(
        "-w",
        "--workers",
        type=int,
        default=4,
        help="Parallel worker threads for batch scanning (default: 4).",
    )
    p_scan.add_argument(
        "--max-files",
        type=int,
        default=20,
        help="Maximum .gguf files to inspect per Hugging Face repository (default: 20).",
    )
    p_scan.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="Per-request HTTP timeout in seconds (default: 30).",
    )
    p_scan.add_argument(
        "--reference-sha256",
        help=(
            "Expected SHA-256 of the file (e.g. from the HF LFS pointer). When it matches, "
            "dead-block content scoring is skipped: a byte-identical upstream artifact cannot "
            "carry injected dead-block steganography. Eliminates false positives on verified downloads."
        ),
    )
    p_scan.add_argument(
        "--json",
        help="Write full machine-readable JSON report to path (use '-' to print JSON only to stdout).",
    )
    p_scan.add_argument("--no-color", action="store_true", help="Disable ANSI color output.")
    p_scan.set_defaults(func=_cmd_scan)

    # `sanitize` subcommand
    p_san = sub.add_parser(
        "sanitize",
        help="Losslessly rebuild a local GGUF file (strip overlays, wipe slack, normalize dead blocks).",
    )
    p_san.add_argument("input", help="Input local .gguf file path.")
    p_san.add_argument("-o", "--output", required=True, help="Output sanitized .gguf file path.")
    p_san.add_argument(
        "--replace-template",
        help="Path to a vetted .jinja file to replace embedded tokenizer.chat_template.",
    )
    p_san.add_argument(
        "--strip-template",
        action="store_true",
        help="Remove tokenizer.chat_template from output GGUF metadata.",
    )
    p_san.add_argument(
        "--keep-last-duplicate",
        action="store_true",
        help="When duplicate metadata keys exist, keep the last occurrence instead of the first.",
    )
    p_san.add_argument(
        "--reference-sha256",
        help=(
            "Expected SHA-256 of the input (e.g. from the HF LFS pointer). When it matches, "
            "dead blocks are left byte-intact so the output stays comparable to the verified upstream artifact."
        ),
    )
    p_san.add_argument(
        "--keep-dead-blocks",
        action="store_true",
        help="Never wipe zero-scale block bytes, even when classified as steganographic (structural-only CDR).",
    )
    p_san.add_argument("--json", help="Write JSON sanitization summary to path (or '-' for stdout).")
    p_san.set_defaults(func=_cmd_sanitize)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
