"""Tests for `extract-template`: which bytes are written, where they are written, how many templates are
taken from a crafted file, and that existing files are kept."""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import pytest

from gguf_radar import cli, hf_scanner
from gguf_radar.cdr import build_test_gguf
from gguf_radar.extract_template import (
    ExtractedTemplates,
    default_output_path,
    extract,
    template_output_path,
    write_templates,
)
from gguf_radar.hf_scanner import MAX_NAMED_TEMPLATES
from gguf_radar.parser import GGUFValueType

STR = int(GGUFValueType.STRING)
DEFAULT = "tokenizer.chat_template"
TOOL_USE = "tokenizer.chat_template.tool_use"
SAFE = "{% for m in messages %}{{ m.role }}: {{ m.content }}{% endfor %}"


def _raw_gguf(path: Path, entries: list[tuple[bytes, bytes]]) -> Path:
    """A GGUF v3 file with string metadata only and no tensors. Keys and values are bytes, so a value
    can hold bytes that are not valid UTF-8."""
    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries))
    for key, value in entries:
        out += struct.pack("<Q", len(key)) + key + struct.pack("<I", STR) + struct.pack("<Q", len(value)) + value
    path.write_bytes(out)
    return path


def _run(argv: list[str]) -> int:
    args = cli.build_parser().parse_args(argv)
    return args.func(args)


def test_default_and_named_templates_are_written(tmp_path: Path) -> None:
    model = build_test_gguf(tmp_path / "m.gguf", chat_template=SAFE, extra_kvs=[(TOOL_USE, STR, "tools")])
    got = extract(str(model))
    assert list(got.templates) == [DEFAULT, TOOL_USE]
    written = write_templates(got, tmp_path / "out" / "t.txt")
    assert [p.name for _, p, _ in written] == ["t.txt", "t.tool_use.txt"]
    assert (tmp_path / "out" / "t.txt").read_bytes() == SAFE.encode()
    assert (tmp_path / "out" / "t.tool_use.txt").read_bytes() == b"tools"
    assert written[0][2] == hashlib.sha256(SAFE.encode()).hexdigest()


def test_bytes_that_are_not_utf8_are_written_as_stored(tmp_path: Path) -> None:
    stored = b"A\xff\xfeB {{ x }}\r\nline2\x1b[31m"
    model = _raw_gguf(tmp_path / "bad.gguf", [(DEFAULT.encode(), stored)])
    got = extract(str(model))
    assert got.raw[DEFAULT] == stored
    assert not got.is_valid_utf8(DEFAULT)
    assert "�" in got.templates[DEFAULT]
    ((_, path, digest),) = write_templates(got, tmp_path / "t.txt")
    assert path.read_bytes() == stored
    assert digest == hashlib.sha256(stored).hexdigest()


def test_last_value_of_a_repeated_key_is_written(tmp_path: Path) -> None:
    model = _raw_gguf(tmp_path / "dup.gguf", [(DEFAULT.encode(), b"first"), (DEFAULT.encode(), b"second")])
    got = extract(str(model))
    assert got.raw[DEFAULT] == b"second"


def test_named_templates_are_limited(tmp_path: Path) -> None:
    entries = [(DEFAULT.encode(), b"main"), (TOOL_USE.encode(), b"tools")]
    entries += [(f"{DEFAULT}.n{i:04d}".encode(), b"t") for i in range(MAX_NAMED_TEMPLATES + 40)]
    model = _raw_gguf(tmp_path / "many.gguf", entries)
    got = extract(str(model))
    assert len(got.templates) == 2 + MAX_NAMED_TEMPLATES
    assert DEFAULT in got.templates and TOOL_USE in got.templates
    assert len(got.skipped) == 40
    everything = extract(str(model), max_named=None)
    assert len(everything.templates) == 2 + MAX_NAMED_TEMPLATES + 40
    assert everything.skipped == []


def test_cli_limits_files_and_all_lifts_the_limit(tmp_path: Path, monkeypatch, capsys) -> None:
    entries = [(DEFAULT.encode(), b"main")]
    entries += [(f"{DEFAULT}.n{i:04d}".encode(), b"t") for i in range(MAX_NAMED_TEMPLATES + 5)]
    model = _raw_gguf(tmp_path / "many.gguf", entries)
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.chdir(out)
    assert _run(["extract-template", str(model)]) == 0
    assert len(list(out.iterdir())) == 1 + MAX_NAMED_TEMPLATES
    assert "5 more named template(s)" in capsys.readouterr().err
    assert _run(["extract-template", str(model), "--all", "--force"]) == 0
    assert len(list(out.iterdir())) == 1 + MAX_NAMED_TEMPLATES + 5


def test_existing_file_is_kept_and_nothing_is_written(tmp_path: Path, capsys) -> None:
    model = build_test_gguf(tmp_path / "m.gguf", chat_template=SAFE, extra_kvs=[(TOOL_USE, STR, "tools")])
    base = tmp_path / "t.txt"
    named = tmp_path / "t.tool_use.txt"
    named.write_text("KEEP")
    assert _run(["extract-template", str(model), str(base)]) == 1
    assert named.read_text() == "KEEP"
    assert not base.exists()
    assert "--force" in capsys.readouterr().err
    assert _run(["extract-template", str(model), str(base), "--force"]) == 0
    assert named.read_bytes() == b"tools"
    assert base.read_bytes() == SAFE.encode()


def test_template_names_cannot_leave_the_folder(tmp_path: Path) -> None:
    names = ["../../../evil", "/abs", "a b", "a_b", "x" * 5000, "", "..\\..\\win"]
    entries = [(DEFAULT.encode(), b"main")] + [(f"{DEFAULT}.{n}".encode(), b"t") for n in names]
    model = _raw_gguf(tmp_path / "names.gguf", entries)
    out = tmp_path / "deep" / "out"
    written = write_templates(extract(str(model)), out / "t.txt")
    paths = [p for _, p, _ in written]
    assert len(set(paths)) == len(names) + 1
    for p in paths:
        assert p.parent == out
        assert len(p.name) < 120
    assert sorted(x.name for x in tmp_path.iterdir()) == ["deep", "names.gguf"]


def test_default_output_name() -> None:
    def name(source: str, remote: bool = False) -> str:
        return default_output_path(ExtractedTemplates(source=source, is_remote=remote)).name

    assert name("/x/Model-Q4_K_M-00001-of-00003.gguf") == "Model-Q4_K_M.chat_template.txt"
    assert name("owner/repo/sub/My Model.gguf@main", remote=True) == "My_Model.chat_template.txt"
    assert name("owner/repo/../../etc/passwd.gguf@main", remote=True) == "passwd.chat_template.txt"
    assert name("CON.gguf") == "_CON.chat_template.txt"
    assert name("nul.gguf") == "_nul.chat_template.txt"
    assert name("....gguf") == "model.chat_template.txt"
    assert template_output_path(Path("t.txt"), DEFAULT) == Path("t.txt")
    assert template_output_path(Path("t"), TOOL_USE) == Path("t.tool_use.txt")


def test_print_shows_control_characters_and_writes_no_file(tmp_path: Path, monkeypatch, capsys) -> None:
    model = _raw_gguf(tmp_path / "esc.gguf", [(DEFAULT.encode(), b"a\x1b[31mb\nc")])
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.chdir(out)
    assert _run(["extract-template", str(model), "--print"]) == 0
    shown = capsys.readouterr().out
    assert "\x1b" not in shown
    assert "a\\x1b[31mb\nc" in shown
    assert list(out.iterdir()) == []
    # The output name comes right after the target: before Python 3.12, argparse does not accept it
    # after an option.
    assert _run(["extract-template", str(model), "x.txt", "--print"]) == 1
    assert _run(["extract-template", str(model), "-"]) == 1


def test_file_without_a_template_is_an_error(tmp_path: Path, capsys) -> None:
    model = _raw_gguf(tmp_path / "none.gguf", [(b"general.architecture", b"llama"), (DEFAULT.encode(), b"  ")])
    assert _run(["extract-template", str(model), str(tmp_path / "t.txt")]) == 1
    assert "No chat template" in capsys.readouterr().err
    assert not (tmp_path / "t.txt").exists()


def test_remote_file_gives_the_stored_bytes(tmp_path: Path, monkeypatch) -> None:
    stored = b"remote \xff template"
    data = _raw_gguf(tmp_path / "r.gguf", [(DEFAULT.encode(), stored), (TOOL_USE.encode(), b"tools")]).read_bytes()

    def fake_range(url, start, end_inclusive, token=None, timeout=30):
        return data[start : end_inclusive + 1], len(data)

    monkeypatch.setattr(hf_scanner, "_http_fetch_range", fake_range)
    got = extract("https://huggingface.co/owner/repo/blob/main/r.gguf")
    assert got.is_remote
    assert got.raw == {DEFAULT: stored, TOOL_USE: b"tools"}
    assert default_output_path(got).name == "r.chat_template.txt"


def test_repository_target_reads_the_first_shard(monkeypatch, tmp_path: Path) -> None:
    data = _raw_gguf(tmp_path / "r.gguf", [(DEFAULT.encode(), b"main")]).read_bytes()
    asked: list[str] = []

    def fake_range(url, start, end_inclusive, token=None, timeout=30):
        asked.append(url)
        return data[start : end_inclusive + 1], len(data)

    files = ["b-00002-of-00002.gguf", "b-00001-of-00002.gguf", "z.gguf", "README.md"]
    monkeypatch.setattr(hf_scanner, "_http_fetch_range", fake_range)
    monkeypatch.setattr("gguf_radar.extract_template.list_repo_files", lambda *a, **k: files)
    got = extract("owner/repo")
    assert "b-00001-of-00002.gguf" in asked[0]
    assert got.other_files == ["z.gguf"]
    with pytest.raises(ValueError):
        monkeypatch.setattr("gguf_radar.extract_template.list_repo_files", lambda *a, **k: ["README.md"])
        extract("owner/repo")


def test_raw_value_is_refused_when_the_offsets_do_not_agree(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from gguf_radar.extract_template import _raw_string_value

    key, value = DEFAULT.encode(), b"main"
    data = _raw_gguf(tmp_path / "m.gguf", [(key, value)]).read_bytes()
    start, end = 24, len(data)

    def read_at(offset: int, size: int) -> bytes:
        return data[offset : offset + size]

    good = SimpleNamespace(value_type=STR, start_offset=start, end_offset=end)
    assert _raw_string_value(read_at, good) == value
    assert _raw_string_value(read_at, SimpleNamespace(value_type=STR, start_offset=start, end_offset=end + 1)) is None
    assert _raw_string_value(read_at, SimpleNamespace(value_type=STR + 1, start_offset=start, end_offset=end)) is None
    assert _raw_string_value(read_at, SimpleNamespace(value_type=STR, start_offset=end - 3, end_offset=end)) is None
