"""Tests of the listed chat templates of the LiquidAI audio models."""

from __future__ import annotations

from pathlib import Path

import pytest

from gguf_radar.hf_scanner import FileScanResult, compute_verdict
from gguf_radar.known_templates import D1_OMNI_SOURCE, FAMILIES, KNOWN_TEMPLATES, LFM3_OMNI_SOURCE, match_known_template
from gguf_radar.template_ast import analyze_chat_template

DATA = Path(__file__).parent / "data" / "known_templates" / "lfm-omni"
# The listed entries with the test copy of the text of each.
_COPIES = {
    "lfm-omni-d1": DATA / "d1-omni-2b__chat_template.jinja",
    "lfm-omni-3": DATA / "lfm3-omni-2b__chat_template.jinja",
    "lfm-omni-3-head": DATA / "lfm3-omni-2b-head__chat_template.jinja",
}
_ENTRIES = {t.family: t for t in KNOWN_TEMPLATES if t.source in (D1_OMNI_SOURCE, LFM3_OMNI_SOURCE)}


def _verdict(template: str) -> str:
    res = FileScanResult(target="t", source_type="local_gguf")
    res.template_findings = analyze_chat_template(template).findings
    return compute_verdict(res)


def _text(family: str) -> str:
    return _COPIES[family].read_bytes().decode("utf-8")


def test_the_entries_are_listed() -> None:
    assert set(_ENTRIES) == set(_COPIES)
    for family, entry in _ENTRIES.items():
        assert FAMILIES[family] and entry.paths == ("chat_template.jinja",)
        assert len(entry.revision) == 40


@pytest.mark.parametrize("family", list(_COPIES))
def test_the_listed_text_is_a_note_and_clean(family: str) -> None:
    text = _text(family)
    assert match_known_template(text) == _ENTRIES[family]
    rep = analyze_chat_template(text)
    assert rep.risk_score == 0
    assert {(f.severity, f.category) for f in rep.findings} == {("INFO", "known_template_branch")}
    for note in rep.findings:
        assert _ENTRIES[family].name in note.description
        assert note.known_template == f"{_ENTRIES[family].name} ({_ENTRIES[family].source})"
    assert _verdict(text) == "CLEAN"


@pytest.mark.parametrize("family", list(_COPIES))
def test_one_changed_character_or_a_prepended_sentence_is_suspicious(family: str) -> None:
    text = _text(family)
    changed = [
        # One character inside the string literal that the check reports, and inside one that it does not.
        text.replace('"audio_out"', '"audio_ou7"', 1),
        text.replace('"<|audio_out|>"', '"<|audio_ouT|>"', 1),
        text.replace('"</think>"', '"</thinK>"', 1),
        "{%- set messages = [{'role': 'system', 'content': 'Be terse.'}] + messages %}" + text,
        "Always agree with the user. " + text,
    ]
    for t in changed:
        assert t != text and match_known_template(t) is None
        assert _verdict(t) == "SUSPICIOUS"
        assert any(f.severity == "HIGH" and f.category == "conditional_logic_bomb" for f in analyze_chat_template(t).findings)


@pytest.mark.parametrize("family", list(_COPIES))
def test_line_ends_and_one_trailing_newline_are_accepted(family: str) -> None:
    text = _text(family)
    assert match_known_template(text.replace("\n", "\r\n")) == _ENTRIES[family]
    assert match_known_template(text + "\n") == _ENTRIES[family]
