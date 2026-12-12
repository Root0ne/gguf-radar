"""Tests for the verdict INCOMPLETE: nothing was found, but a part was not checked.

CLEAN has one meaning: every check ran on the whole file and found nothing. The verdict follows from
what the scan read, not from the option that was used.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from gguf_radar import cli, hf_scanner
from gguf_radar.cdr import build_test_gguf
from gguf_radar.hf_scanner import (
    INCOMPLETE,
    FileScanResult,
    _combine_verdicts,
    compute_verdict,
    scan_hf_target,
    scan_local_gguf,
    scan_local_template_file,
    scan_remote_gguf_file,
)
from gguf_radar.parser import parse_gguf_file


def _serve(monkeypatch: pytest.MonkeyPatch, data: bytes) -> list[tuple[int, int]]:
    """Answers the Range requests of a Hugging Face scan from `data` and records the ranges."""
    asked: list[tuple[int, int]] = []

    def fake_range(url, start, end_inclusive, token=None, timeout=30):
        asked.append((start, end_inclusive))
        return data[start : end_inclusive + 1], len(data)

    monkeypatch.setattr(hf_scanner, "_http_fetch_range", fake_range)
    return asked


def test_the_order_of_the_verdicts() -> None:
    assert _combine_verdicts(["CLEAN", INCOMPLETE]) == INCOMPLETE
    assert _combine_verdicts([INCOMPLETE, "ERROR"]) == "ERROR"
    assert _combine_verdicts([INCOMPLETE, "SUSPICIOUS"]) == "SUSPICIOUS"
    assert _combine_verdicts([INCOMPLETE, "MALICIOUS"]) == "MALICIOUS"
    assert _combine_verdicts(["CLEAN", "CLEAN"]) == "CLEAN"


def test_the_verdict_follows_from_what_was_not_checked() -> None:
    res = FileScanResult(target="x", source_type="local")
    assert compute_verdict(res) == "CLEAN"
    res.not_checked.append({"part": "weights", "status": "not_checked", "reason": "r"})
    assert compute_verdict(res) == INCOMPLETE
    res.overlay_bytes = 16
    assert compute_verdict(res) == "SUSPICIOUS"
    res.error = "unreadable"
    assert compute_verdict(res) == "ERROR"


def test_a_full_local_scan_of_a_clean_file_is_clean(tmp_path: Path) -> None:
    res = scan_local_gguf(build_test_gguf(tmp_path / "clean.gguf"))
    assert res.verdict == "CLEAN"
    assert res.not_checked == []


def test_a_hugging_face_scan_never_reads_the_weights_and_is_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = build_test_gguf(tmp_path / "r.gguf").read_bytes()
    _serve(monkeypatch, data)
    res = scan_remote_gguf_file("owner/repo", "r.gguf")
    assert res.error is None
    assert res.verdict == INCOMPLETE
    expected = {
        "part": "weights",
        "status": "not_checked",
        "reason": "a Hugging Face scan does not download the weights",
    }
    assert expected in res.not_checked


def test_a_hugging_face_scan_with_hidden_data_in_the_weights_is_not_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = build_test_gguf(tmp_path / "dead.gguf", inject_dead_block_marker=b"HIDDEN_ZERO_SCALE_PAYLOAD_123456")
    assert scan_local_gguf(path).verdict in ("SUSPICIOUS", "MALICIOUS")
    _serve(monkeypatch, path.read_bytes())
    assert scan_remote_gguf_file("owner/repo", "dead.gguf").verdict == INCOMPLETE


def test_a_hugging_face_scan_still_reports_a_finding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = build_test_gguf(
        tmp_path / "ov.gguf", trailing_overlay_bytes=b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 504
    )
    _serve(monkeypatch, path.read_bytes())
    assert scan_remote_gguf_file("owner/repo", "ov.gguf").verdict == "MALICIOUS"


def test_a_repository_of_gguf_files_is_incomplete_and_exits_with_3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = build_test_gguf(tmp_path / "m.gguf").read_bytes()
    _serve(monkeypatch, data)
    monkeypatch.setattr(hf_scanner, "_http_get_json", lambda *a, **k: {"siblings": [{"rfilename": "m.gguf"}]})

    assert scan_hf_target("owner/repo").verdict == INCOMPLETE

    assert cli.main(["scan", "owner/repo", "--no-color"]) == 3
    out = capsys.readouterr().out
    assert "[INCOMPLETE] owner/repo" in out
    assert "Not checked: the weights (a Hugging Face scan does not download the weights)" in out
    assert "Warning: 1 target(s) are INCOMPLETE" in out

    assert cli.main(["scan", "owner/repo", "--accept-incomplete", "--no-color"]) == 0
    assert "[INCOMPLETE] owner/repo" in capsys.readouterr().out

    assert cli.main(["scan", "owner/repo", "--json", "-"]) == 3
    entry = json.loads(capsys.readouterr().out)["results"][0]["files"][0]
    assert entry["verdict"] == "INCOMPLETE"
    assert "weights" in [e["part"] for e in entry["not_checked"]]


def test_a_template_file_is_read_completely_and_can_be_clean(tmp_path: Path) -> None:
    p = tmp_path / "chat_template.jinja"
    p.write_text("{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}", encoding="utf-8")
    res = scan_local_template_file(str(p))
    assert res.verdict == "CLEAN"
    assert res.not_checked == []


def test_a_limit_on_the_tensors_makes_the_weights_partly_checked(tmp_path: Path) -> None:
    path = build_test_gguf(tmp_path / "clean.gguf")
    full = parse_gguf_file(path, inspect_slack=True, inspect_dead_blocks=True)
    assert full.dead_block_report is not None and full.dead_block_report.tensors_not_scanned == 0
    assert full.padding_bytes_not_read == 0 and full.eof_bytes_not_read == 0
    scanned = full.dead_block_report.tensors_scanned
    if scanned < 1:
        pytest.skip("the fixture has no tensor of an inspected type")
    res = scan_local_gguf(path, max_dead_block_tensors=0)
    assert res.verdict == INCOMPLETE
    assert [(e["part"], e["status"]) for e in res.not_checked] == [("weights", "partly_checked")]


def test_bytes_after_the_last_tensor_that_were_not_read_are_reported(tmp_path: Path) -> None:
    # 5 MiB of zero bytes after the last tensor: the check reads the first 4 MiB and the last 64 KiB.
    path = build_test_gguf(tmp_path / "long_end.gguf", trailing_overlay_bytes=b"\x00" * (5 * 1024 * 1024))
    rep = parse_gguf_file(path, inspect_slack=True, inspect_dead_blocks=True)
    assert rep.eof_bytes_not_read == 5 * 1024 * 1024 - 4 * 1024 * 1024 - 65536
    res = scan_local_gguf(path)
    assert ("end_of_file", "partly_checked") in [(e["part"], e["status"]) for e in res.not_checked]
    assert res.verdict != "CLEAN"


def _one_tensor_gguf(path: Path, ggml_type: int, rel_offset: int, lead: bytes = b"") -> Path:
    """A GGUF v3 file with no metadata and one tensor of 32 elements, written by hand."""
    name = b"t"
    head = struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
    head += struct.pack("<Q", len(name)) + name
    head += struct.pack("<IQIQ", 1, 32, ggml_type, rel_offset)
    head += b"\x00" * (-len(head) % 32)
    path.write_bytes(head + lead + struct.pack("<32f", *[0.5] * 32))
    return path


def test_a_tensor_of_an_unknown_type_makes_the_end_of_the_file_unchecked(tmp_path: Path) -> None:
    known = scan_local_gguf(_one_tensor_gguf(tmp_path / "f32.gguf", 0, 0))
    assert known.verdict == "CLEAN" and known.not_checked == []

    res = scan_local_gguf(_one_tensor_gguf(tmp_path / "unknown.gguf", 999, 0))
    assert res.verdict == INCOMPLETE
    parts = [(e["part"], e["status"]) for e in res.not_checked]
    assert parts == [("end_of_file", "not_checked"), ("weights", "partly_checked")]


def test_bytes_before_the_first_tensor_are_read(tmp_path: Path) -> None:
    zero_lead = scan_local_gguf(_one_tensor_gguf(tmp_path / "zero.gguf", 0, 32, lead=b"\x00" * 32))
    assert zero_lead.verdict == "CLEAN" and zero_lead.not_checked == []

    hidden = scan_local_gguf(_one_tensor_gguf(tmp_path / "hidden.gguf", 0, 32, lead=b"HIDDEN_DATA_BEFORE_FIRST_TENSOR!"))
    assert hidden.verdict == "MALICIOUS"
    assert hidden.slack_nonzero_bytes > 0
