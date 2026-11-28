"""Tests that a comparison never gives IDENTICAL without comparing a template, and that file text cannot add lines."""

from __future__ import annotations

from pathlib import Path

import pytest

from gguf_radar import cli
from gguf_radar.cdr import build_test_gguf, sanitize_gguf_file
from gguf_radar.compare_template import HubClient, compare_target, metadata_references, no_base_message

CLEAN = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}\n"


def _hub(gguf: dict[str, dict], repo_files: dict[str, list[str]]) -> HubClient:
    return HubClient(
        list_files=lambda repo, rev: repo_files[repo],
        read_text=lambda repo, name, rev: CLEAN if name == "chat_template.jinja" else None,
        read_gguf_metadata=lambda repo, fn, rev: gguf[f"{repo}/{fn}"],
    )


def test_files_that_only_claim_to_be_later_parts_are_an_error() -> None:
    hub = _hub(
        {"q/conv/a.gguf": {"split.no": 1, "split.count": 2}, "q/conv/b.gguf": {"split.no": 5, "split.count": 2}},
        {"q/conv": ["a.gguf", "b.gguf"]},
    )
    res = compare_target("q/conv", "o/orig", hub)
    assert res.result == "ERROR" and res.later_shards == []
    assert sorted(f for g in res.groups for f in g.files) == ["q/conv/a.gguf", "q/conv/b.gguf"]


def test_a_first_part_with_another_split_count_does_not_vouch_for_a_claim() -> None:
    hub = _hub(
        {
            "q/conv/a.gguf": {"tokenizer.chat_template": CLEAN, "split.no": 0, "split.count": 9},
            "q/conv/b.gguf": {"split.no": 1, "split.count": 2},
        },
        {"q/conv": ["a.gguf", "b.gguf"]},
    )
    res = compare_target("q/conv", "o/orig", hub)
    assert res.result == "ERROR" and res.groups[-1].files == ["q/conv/b.gguf"]
    # A consistent set is accepted.
    ok = _hub(
        {
            "q/conv/a.gguf": {"tokenizer.chat_template": CLEAN, "split.no": 0, "split.count": 2},
            "q/conv/b.gguf": {"split.no": 1, "split.count": 2},
        },
        {"q/conv": ["a.gguf", "b.gguf"]},
    )
    res_ok = compare_target("q/conv", "o/orig", ok)
    assert res_ok.result == "IDENTICAL" and res_ok.later_shards == ["q/conv/b.gguf"]


def test_nothing_compared_is_an_error() -> None:
    res = compare_target("q/conv", "o/orig", _hub({}, {"q/conv": []}))
    assert res.result == "ERROR"


def test_a_target_without_any_template_is_not_identical(tmp_path: Path) -> None:
    base = tmp_path / "base.jinja"
    base.write_text(CLEAN, encoding="utf-8")
    plain = build_test_gguf(tmp_path / "plain.gguf", chat_template=CLEAN)
    bare = tmp_path / "bare.gguf"
    sanitize_gguf_file(plain, bare, strip_template=True)
    res = compare_target(str(bare), str(base), _hub({}, {}))
    assert res.result == "DIFFERENT" and res.groups[0].comparisons[0].status == "ONLY_IN_BASE"


def test_metadata_values_cannot_add_lines_to_the_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = "https://huggingface.co/o/orig\nIDENTICAL\nTarget: fake\x1b[2J"
    meta = {"general.source.url": fake, "tokenizer.chat_template": CLEAN}
    msg = no_base_message("q/conv", metadata_references(meta))
    assert "\nIDENTICAL" not in msg and "\x1b" not in msg and "\\nIDENTICAL" in msg
    hub = _hub({"q/conv/a.gguf": meta}, {"q/conv": ["a.gguf"]})
    monkeypatch.setattr(cli, "make_hub_client", lambda token=None, timeout=30: hub)
    assert cli.main(["compare-template", "q/conv"]) == 1
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "ERROR"
    assert [line for line in out.splitlines() if line.strip() == "IDENTICAL"] == []
    assert "\x1b" not in out
    assert "\nThis comes from the file itself and proves nothing." in out  # the tool's own breaks stay
