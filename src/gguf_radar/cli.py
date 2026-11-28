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
    if f.zero_scale_content:
        print(f"      Zero-scale blocks: hidden content found ({', '.join(f.zero_scale_content)})")
    if f.dead_block_payloads > 0:
        print(
            f"      Zero-scale blocks: {f.dead_block_payloads:,} block(s) hold bytes "
            "that do not look like quantizer output"
        )
    if f.neg_zero_scales > 0:
        print(f"      Zero-scale blocks: {f.neg_zero_scales:,} scale(s) are stored as negative zero")
    if f.zero_scale_data_blocks > 0 and not f.zero_scale_content and f.dead_block_payloads == 0:
        print(
            f"      Note: {f.zero_scale_data_blocks:,} zero-scale block(s) hold unused bytes. "
            "This is normal quantizer output and does not affect the verdict."
        )
    if f.template_findings:
        print(f"      Chat template findings (risk={f.template_risk_score}/100, sha256={f.template_sha256[:16]}...):")
        for tf in f.template_findings:
            print(f"        - [{tf.severity}] {tf.category}: {tf.description}")
    for anom in f.anomalies:
        if "Trailing EOF overlay" not in anom and "Zero-scale blocks" not in anom and "Non-zero hidden bytes" not in anom:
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
        print(f"  0x8000 scales normalized:   {res.neg_zero_scales_normalized}")
        print(f"  Duplicate keys removed:     {res.duplicate_keys_removed}")
        print(f"  Chat template action:       {res.template_action}")
        print("  Model weights:              unchanged, only unused bytes were cleared")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="gguf-radar",
        description=(
            "Check LLM model files for hidden malware and poisoned chat templates without "
            "running them, and build clean copies of GGUF files."
        ),
    )
    ap.add_argument("-V", "--version", action="version", version=f"gguf-radar {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    # `scan` subcommand
    p_scan = sub.add_parser(
        "scan",
        help="Check local files, folders or Hugging Face models.",
    )
    p_scan.add_argument(
        "targets",
        nargs="*",
        help="Files, folders, Hugging Face addresses or owner/name pairs to check.",
    )
    p_scan.add_argument(
        "-l",
        "--list",
        help="A text file with one target on each line.",
    )
    p_scan.add_argument(
        "-t",
        "--token",
        help="Hugging Face token for private or gated models. You can also set HF_TOKEN.",
    )
    p_scan.add_argument(
        "--no-token",
        action="store_true",
        help="Scan without a token even if HF_TOKEN is set.",
    )
    p_scan.add_argument(
        "-w",
        "--workers",
        type=int,
        default=4,
        help="How many targets to scan at the same time. The default is 4.",
    )
    p_scan.add_argument(
        "--max-files",
        type=int,
        default=20,
        help="The most GGUF files to check in one Hugging Face repository. The default is 20.",
    )
    p_scan.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="Seconds to wait for each request to Hugging Face. The default is 30.",
    )
    p_scan.add_argument(
        "--json",
        help="Save the full report as JSON to this file. Use - to print only the JSON.",
    )
    p_scan.add_argument("--no-color", action="store_true", help="Turn off colored output.")
    p_scan.set_defaults(func=_cmd_scan)

    # `sanitize` subcommand
    p_san = sub.add_parser(
        "sanitize",
        help="Build a clean copy of a local GGUF file with the same weights.",
    )
    p_san.add_argument("input", help="The GGUF file to clean.")
    p_san.add_argument("-o", "--output", required=True, help="Where to write the clean copy.")
    p_san.add_argument(
        "--replace-template",
        help="Replace the chat template with the template in this .jinja file.",
    )
    p_san.add_argument(
        "--strip-template",
        action="store_true",
        help="Remove the chat template from the clean copy.",
    )
    p_san.add_argument(
        "--keep-last-duplicate",
        action="store_true",
        help="When a metadata key appears twice, keep the last copy instead of the first.",
    )
    p_san.add_argument("--json", help="Save the summary as JSON to this file. Use - to print only the JSON.")
    p_san.set_defaults(func=_cmd_sanitize)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
