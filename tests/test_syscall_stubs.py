"""System call stubs in padding and in the bytes after the last tensor.

Every sample is harmless: it asks for the process identifier and then exits.
"""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from gguf_radar.cdr import build_test_gguf
from gguf_radar.hf_scanner import scan_local_gguf
from gguf_radar.parser import MIN_SYSCALL_STUBS, SYSCALL_CONVENTIONS, inspect_slack_bytes

X64 = "x86-64 syscall stubs"
X86 = "x86 int 0x80 syscall stubs"
A64_LINUX = "AArch64 Linux syscall stubs"
A64_MACOS = "AArch64 macOS syscall stubs"

# (label, name of the load form, first stub, second stub, instructions as a disassembler prints them)
SAMPLES = [
    (X64, "push imm8; pop rax", "6a27580f05", "31ff6a3c580f05", "push pop syscall xor push pop syscall"),
    (X64, "mov eax, imm32", "b8270000000f05", "31ffb83c0000000f05", "mov syscall xor mov syscall"),
    (X64, "mov rax, imm32", "48c7c0270000000f05", "31ff48c7c03c0000000f05", "mov syscall xor mov syscall"),
    (X64, "xor eax, eax; mov al, imm8", "31c0b0270f05", "31ff31c0b03c0f05", "xor mov syscall xor xor mov syscall"),
    (X64, "mov eax, imm32 with the macOS class", "b8140000020f05", "31ffb8010000020f05", "mov syscall xor mov syscall"),
    (X86, "push imm8; pop eax", "6a1458cd80", "31db6a0158cd80", "push pop int xor push pop int"),
    (X86, "mov eax, imm32", "b814000000cd80", "31dbb801000000cd80", "mov int xor mov int"),
    (X86, "mov eax, imm32 in the c7 form", "c7c014000000cd80", "31dbc7c001000000cd80", "mov int xor mov int"),
    (X86, "xor eax, eax; mov al, imm8", "31c0b014cd80", "31db31c0b001cd80", "xor mov int xor xor mov int"),
    (A64_LINUX, "mov x8", "881580d2010000d4", "a80b80d2000080d2010000d4", "mov svc mov mov svc"),
    (A64_LINUX, "mov w8", "88158052010000d4", "000080d2a80b8052010000d4", "mov svc mov mov svc"),
    (A64_MACOS, "mov x16", "900280d2011000d4", "000080d2300080d2011000d4", "mov svc mov mov svc"),
    (A64_MACOS, "mov w16", "90028052011000d4", "30008052000080d2011000d4", "mov svc mov mov svc"),
]
IDS = [f"{label}: {form}" for label, form, *_ in SAMPLES]


def _stub_hits(raw: bytes) -> list[str]:
    return [m for m in inspect_slack_bytes("overlay", 0, raw).magic_hits if "syscall stubs" in m]


def test_the_table_has_the_four_conventions_and_a_threshold_of_two() -> None:
    assert [c.label for c in SYSCALL_CONVENTIONS] == [X64, X86, A64_LINUX, A64_MACOS]
    assert all(c.source for c in SYSCALL_CONVENTIONS)
    assert MIN_SYSCALL_STUBS == 2


@pytest.mark.parametrize(("label", "form", "first", "second", "mnemonics"), SAMPLES, ids=IDS)
def test_two_stubs_after_the_last_tensor_are_malicious(
    tmp_path: Path, label: str, form: str, first: str, second: str, mnemonics: str
) -> None:
    code = bytes.fromhex(first) + bytes.fromhex(second)
    src = build_test_gguf(tmp_path / "code.gguf", trailing_overlay_bytes=code + b"\x00" * 16)
    res = scan_local_gguf(src)
    assert res.verdict == "MALICIOUS"
    assert [m.split(" @ ")[0] for m in res.overlay_magic if "syscall stubs" in m] == [label]


@pytest.mark.parametrize(("label", "form", "first", "second", "mnemonics"), SAMPLES, ids=IDS)
def test_one_stub_is_not_a_finding(label: str, form: str, first: str, second: str, mnemonics: str) -> None:
    assert _stub_hits(bytes.fromhex(first) + b"\x00" * 64) == []
    assert _stub_hits(b"\x00" * 64 + bytes.fromhex(second)) == []


@pytest.mark.parametrize(("label", "form", "first", "second", "mnemonics"), SAMPLES, ids=IDS)
def test_the_sample_bytes_decode_to_the_named_instructions(
    label: str, form: str, first: str, second: str, mnemonics: str
) -> None:
    capstone = pytest.importorskip("capstone")
    arch, mode = {
        X64: (capstone.CS_ARCH_X86, capstone.CS_MODE_64),
        X86: (capstone.CS_ARCH_X86, capstone.CS_MODE_32),
        A64_LINUX: (capstone.CS_ARCH_ARM64, capstone.CS_MODE_ARM),
        A64_MACOS: (capstone.CS_ARCH_ARM64, capstone.CS_MODE_ARM),
    }[label]
    code = bytes.fromhex(first) + bytes.fromhex(second)
    decoded = list(capstone.Cs(arch, mode).disasm(code, 0))
    assert sum(i.size for i in decoded) == len(code)
    assert " ".join(i.mnemonic for i in decoded) == mnemonics


def test_stubs_of_two_different_conventions_do_not_add_up() -> None:
    one_of_each = bytes.fromhex("6a27580f05") + b"\x00" * 3 + bytes.fromhex("6a1458cd80")
    assert _stub_hits(one_of_each) == []


def test_the_first_offset_is_reported() -> None:
    raw = b"\x00" * 40 + bytes.fromhex("b8270000000f05") + b"\x00" * 9 + bytes.fromhex("b83c0000000f05")
    assert _stub_hits(raw) == [f"{X64} @ +40"]


def test_the_offset_is_that_of_the_earliest_load_before_the_first_kernel_instruction() -> None:
    two_loads = bytes.fromhex("6a27586a3c580f05")
    assert _stub_hits(b"\x00" * 7 + two_loads + b"\x00" * 5 + two_loads) == [f"{X64} @ +7"]


def test_a_large_number_is_not_a_call_number() -> None:
    # mov eax, 0x12345678 and mov x8, #0x8000 are loads, but not of a call number.
    assert _stub_hits(bytes.fromhex("b8785634120f05") * 2) == []
    assert _stub_hits(bytes.fromhex("b8270200000f05") * 2) == []
    assert _stub_hits(bytes.fromhex("48c7c0270200000f05") * 2) == []
    assert _stub_hits(bytes.fromhex("6a80580f05") * 2) == []
    assert _stub_hits(bytes.fromhex("080090d2010000d4") * 2) == []


def test_the_kernel_instruction_must_be_near() -> None:
    far = bytes.fromhex("6a2758") + b"\x90" * 13 + bytes.fromhex("0f05")
    near = bytes.fromhex("6a2758") + b"\x90" * 12 + bytes.fromhex("0f05")
    assert _stub_hits(far * 2) == []
    assert _stub_hits(near * 2) == [f"{X64} @ +0"]


def test_aarch64_needs_whole_instructions_between_load_and_call() -> None:
    whole = bytes.fromhex("881580d2") + b"\x1f\x20\x03\xd5" * 3 + bytes.fromhex("010000d4")
    too_far = bytes.fromhex("881580d2") + b"\x1f\x20\x03\xd5" * 4 + bytes.fromhex("010000d4")
    shifted = bytes.fromhex("881580d2") + b"\x00\x00" + bytes.fromhex("010000d4")
    assert _stub_hits(whole * 2) == [f"{A64_LINUX} @ +0"]
    assert _stub_hits(too_far * 2) == []
    assert _stub_hits(shifted * 2) == []


def test_quiet_on_random_bytes_and_on_number_arrays() -> None:
    rng = np.random.default_rng(0)
    samples = [
        rng.integers(0, 256, 16 << 20, dtype=np.uint8).tobytes(),
        rng.normal(0, 0.02, 4 << 20).astype(np.float32).tobytes(),
        rng.normal(0, 0.02, 8 << 20).astype(np.float16).tobytes(),
        rng.normal(0, 30, 16 << 20).clip(-127, 127).astype(np.int8).tobytes(),
    ]
    for raw in samples:
        assert _stub_hits(raw) == []


CRAFTED = {
    "stubs back to back": bytes.fromhex("6a00580f05"),
    "loads without the kernel instruction": bytes.fromhex("6a0058"),
    "kernel instructions only": bytes.fromhex("0f05cd80010000d4011000d4"),
    "AArch64 loads without svc": bytes.fromhex("881580d2900280d2"),
    "short loads": bytes.fromhex("31c0b0"),
}


@pytest.mark.parametrize("unit", list(CRAFTED.values()), ids=list(CRAFTED))
def test_a_crafted_region_costs_little_time_and_memory(unit: bytes) -> None:
    raw = unit * ((16 << 20) // len(unit))
    started = time.perf_counter()
    inspect_slack_bytes("overlay", 0, raw)
    assert time.perf_counter() - started < 2.0
    tracemalloc.start()
    inspect_slack_bytes("overlay", 0, raw)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 1_000_000


@pytest.mark.parametrize(("label", "form", "first", "second", "mnemonics"), SAMPLES, ids=IDS)
def test_a_stub_is_found_wherever_a_piece_of_the_search_ends(
    label: str, form: str, first: str, second: str, mnemonics: str
) -> None:
    from gguf_radar import parser

    stub = bytes.fromhex(first)
    for at in range(parser._STUB_PIECE - len(stub) - 2, parser._STUB_PIECE + 2):
        raw = bytearray(2 * parser._STUB_PIECE)
        raw[at : at + len(stub)] = stub
        raw[-len(stub) :] = stub
        hits = _stub_hits(bytes(raw))
        assert len(hits) == 1 and hits[0].startswith(label), at
        # The same stub alone must not be counted in two pieces.
        raw[-len(stub) :] = bytes(len(stub))
        assert _stub_hits(bytes(raw)) == [], at


def test_empty_and_very_short_regions() -> None:
    for n in range(8):
        assert _stub_hits(b"\x0f" * n) == []
    assert _stub_hits(bytes.fromhex("6a27580f05")) == []
