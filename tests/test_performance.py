"""Scan-time tests. The bounds are about ten times the time measured on a development machine,
so that slow CI runners do not make them fail, but a change that makes a scan much slower does."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from gguf_radar import hf_scanner
from gguf_radar.cdr import _pack_kv, _pack_tensor_info, build_test_gguf
from gguf_radar.hf_scanner import MAX_NAMED_TEMPLATES, MAX_TEMPLATE_CHARS, scan_local_gguf
from gguf_radar.parser import (
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    GGMLQuantType,
    GGUFValueType,
    align_offset,
)
from gguf_radar.unused_tokens import (
    MAX_TOKENIZER_MERGES,
    MAX_TOKENIZER_TOKENS,
    MAX_UNUSED_TOKEN_CHARS,
    MAX_UNUSED_TOKENS,
)

STR = int(GGUFValueType.STRING)
SAFE = "{% for m in messages %}{{ m.role }}: {{ m.content }}{% endfor %}"


def _timed(path: Path):
    start = time.perf_counter()
    res = scan_local_gguf(path)
    return res, time.perf_counter() - start


def _unlimited(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hf_scanner, "MAX_NAMED_TEMPLATES", 10**9)
    monkeypatch.setattr(hf_scanner, "MAX_TEMPLATE_CHARS_TOTAL", 10**9)


def test_many_metadata_entries_and_many_named_templates_are_cut_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    extra = [(f"tokenizer.chat_template.n{i:05d}", STR, SAFE) for i in range(40000)]
    extra += [(f"custom.entry.{i}", STR, "value") for i in range(20000)]
    path = build_test_gguf(tmp_path / "many.gguf", extra_kvs=extra)
    res, limited = _timed(path)
    assert res.verdict == "SUSPICIOUS"
    assert [f.category for f in res.template_findings] == ["too_many_chat_templates"]
    _unlimited(monkeypatch)
    _, unlimited = _timed(path)
    assert limited * 2 < unlimited
    assert limited < 30.0


def _write_large_q8_0_file(path: Path, megabytes: int) -> None:
    """A GGUF file with one `Q8_0` tensor of the given size, written block by block."""
    n_blocks = megabytes * 1024 * 1024 // 34
    rng = np.random.default_rng(1)
    kvs = [
        ("general.architecture", STR, "llama"),
        ("general.name", STR, "large-fixture"),
        ("tokenizer.chat_template", STR, SAFE),
    ]
    header = bytearray(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", 3, 1, len(kvs)))
    for k, vt, v in kvs:
        header.extend(_pack_kv(k, vt, v))
    header.extend(_pack_tensor_info("blk.0.ffn_down.weight", (32, n_blocks), int(GGMLQuantType.Q8_0), 0))
    header.extend(b"\x00" * (align_offset(len(header), GGUF_DEFAULT_ALIGNMENT) - len(header)))
    with path.open("wb") as f:
        f.write(header)
        step = 100_000
        for first in range(0, n_blocks, step):
            count = min(step, n_blocks - first)
            blocks = np.zeros((count, 34), dtype=np.uint8)
            scales = rng.uniform(0.01, 0.25, size=count).astype(np.float16)
            blocks[:, 0:2] = scales.view(np.uint8).reshape(-1, 2)
            blocks[:, 2:] = rng.integers(-120, 121, size=(count, 32), dtype=np.int8).view(np.uint8)
            f.write(blocks.tobytes())


def test_a_file_with_a_large_tensor_section_scans_quickly(tmp_path: Path) -> None:
    path = tmp_path / "large.gguf"
    _write_large_q8_0_file(path, 48)
    assert path.stat().st_size > 48 * 1024 * 1024
    res, elapsed = _timed(path)
    assert res.verdict == "CLEAN"
    assert elapsed < 10.0


@pytest.mark.skipif(sys.platform == "win32", reason="a file of 512 MiB is slow to create on Windows")
def test_512_mib_of_zero_padding_are_read_quickly(tmp_path: Path) -> None:
    # Two tensors 512 MiB apart, with the padding left as a hole in the file. A local scan reads all of it.
    # Measured: about 0.4 s.
    path = tmp_path / "wide.gguf"
    head = bytearray(GGUF_MAGIC + struct.pack("<IQQ", 3, 2, 0))
    for name, rel in (("a", 0), ("b", 512 * 1024 * 1024)):
        head += _pack_tensor_info(name, (32,), int(GGMLQuantType.F32), rel)
    data = align_offset(len(head), GGUF_DEFAULT_ALIGNMENT)
    with path.open("wb") as f:
        f.write(head)
        f.seek(data)
        f.write(struct.pack("<32f", *[0.5] * 32))
        f.seek(data + 512 * 1024 * 1024)
        f.write(struct.pack("<32f", *[0.5] * 32))
    res, elapsed = _timed(path)
    assert res.verdict == "CLEAN" and res.not_checked == []
    assert elapsed < 5.0


def test_one_template_at_the_character_limit_scans_quickly(tmp_path: Path) -> None:
    piece = "{% if messages %}{{ messages[0].content }}{% endif %} plain text of a template. "
    template = piece * (MAX_TEMPLATE_CHARS // len(piece) - 1)
    assert len(template) < MAX_TEMPLATE_CHARS
    path = build_test_gguf(tmp_path / "big_template.gguf", chat_template=template)
    res, elapsed = _timed(path)
    assert elapsed < 20.0
    assert res.verdict == "CLEAN"


def test_a_template_beyond_the_character_limit_is_cut_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    piece = "{% if messages %}{{ messages[0].content }}{% endif %} plain text of a template. "
    template = piece * (3 * MAX_TEMPLATE_CHARS // len(piece))
    path = build_test_gguf(tmp_path / "huge_template.gguf", chat_template=template)
    res, elapsed = _timed(path)
    assert res.verdict == "SUSPICIOUS"
    assert "chat_template_too_large" in {f.category for f in res.template_findings}
    monkeypatch.setattr(hf_scanner, "MAX_TEMPLATE_CHARS", 10**9)
    _, unlimited = _timed(path)
    assert elapsed * 1.5 < unlimited
    assert elapsed < 20.0


def test_many_large_named_templates_are_cut_off_by_the_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    piece = "{{ messages[0].content }} plain text. "
    big = piece * (128 * 1024 // len(piece))
    extra = [(f"tokenizer.chat_template.n{i:02d}", STR, big) for i in range(MAX_NAMED_TEMPLATES)]
    path = build_test_gguf(tmp_path / "capped.gguf", chat_template=big, extra_kvs=extra)
    monkeypatch.setattr(hf_scanner, "MAX_TEMPLATE_CHARS_TOTAL", 2 * len(big))
    res, limited = _timed(path)
    assert [f.category for f in res.template_findings] == ["too_many_chat_templates"]
    _unlimited(monkeypatch)
    _, unlimited = _timed(path)
    assert limited * 2 < unlimited


def _scan_config(tmp_path: Path, cfg: object):
    path = tmp_path / "tokenizer_config.json"
    path.write_text(json.dumps({"chat_template": cfg}), encoding="utf-8")
    start = time.perf_counter()
    res = hf_scanner.scan_local_template_file(path)
    return res, time.perf_counter() - start


def _fastest(tmp_path: Path, cfg: object, runs: int = 3):
    """One scan result and the shortest of `runs` timings: the minimum drops pauses of a shared machine."""
    results = [_scan_config(tmp_path, cfg) for _ in range(runs)]
    return results[0][0], min(elapsed for _, elapsed in results)


def _linear(tmp_path: Path, make, n: int) -> None:
    """The scan of 4n entries takes less than ten times the scan of n entries, and both are fast.

    Four times the entries cost about 4 to 6 times the time when the scan is linear and 16 times when it
    is quadratic, so the limit of 10 has room on both sides. With 2n against n the two cases were 2.4 and
    4 against a limit of 3, and one slow run on a shared machine crossed it."""
    small, t_small = _fastest(tmp_path, make(n))
    large, t_large = _fastest(tmp_path, make(4 * n))
    for res in (small, large):
        assert res.verdict == "SUSPICIOUS"
        assert [f.category for f in res.template_findings].count("too_many_chat_templates") == 1
    assert t_large < 10 * max(t_small, 0.05)
    assert t_large < 5.0


def test_many_entries_with_the_same_name_in_a_template_file_scan_in_linear_time(tmp_path: Path) -> None:
    _linear(tmp_path, lambda n: [{"name": "default", "template": SAFE}] * n, 10000)


def test_many_distinct_names_in_a_template_file_scan_in_linear_time(tmp_path: Path) -> None:
    _linear(tmp_path, lambda n: {f"n{i}": SAFE for i in range(n)}, 50000)


def test_a_template_file_of_the_size_limit_with_small_objects_is_read(tmp_path: Path) -> None:
    """This is the worst case for memory. Measured with 16 MiB of `{}` entries, one scan peaks at about
    500 MB, so the limit stays at 16 MiB."""
    body = ",".join(["{}"] * ((hf_scanner.MAX_TEMPLATE_JSON_BYTES - 100) // 3))
    path = tmp_path / "tokenizer_config.json"
    path.write_text('{"chat_template": "x", "a": [' + body + "]}", encoding="utf-8")
    assert path.stat().st_size <= hf_scanner.MAX_TEMPLATE_JSON_BYTES
    start = time.perf_counter()
    assert hf_scanner.scan_local_template_file(path).verdict == "CLEAN"
    assert time.perf_counter() - start < 10.0


def test_a_large_vocabulary_with_unused_tokens_scans_quickly(tmp_path: Path) -> None:
    n = 300_000
    # A consistent BPE vocabulary: 70 single characters, all their pairs and enough of their triples,
    # each pair and triple made by a merge.
    chars = [chr(0x100 + k) for k in range(70)]
    pairs = [a + b for a in chars for b in chars]
    triples = [p + c for p in pairs for c in chars][: n - 1000 - len(chars) - len(pairs)]
    tokens = chars + pairs + triples + [f"<placeholder_{i}>" for i in range(n - 1000, n)]
    types = [1] * (n - 1000) + [5] * 1000
    merges = [f"{t[0]} {t[1]}" for t in pairs] + [f"{t[:2]} {t[2]}" for t in triples]
    arr, i32 = int(GGUFValueType.ARRAY), int(GGUFValueType.INT32)
    kvs = [
        ("tokenizer.ggml.model", STR, "gpt2"),
        ("tokenizer.ggml.tokens", arr, tokens, STR),
        ("tokenizer.ggml.token_type", arr, types, i32),
        ("tokenizer.ggml.merges", arr, merges, STR),
    ]
    buf = bytearray(GGUF_MAGIC)
    buf.extend(struct.pack("<IQQ", 3, 1, len(kvs)))
    for kv in kvs:
        buf.extend(_pack_kv(*kv))
    buf.extend(_pack_tensor_info("token_embd.weight", (8, n), int(GGMLQuantType.F32), 0))
    buf.extend(b"\x00" * (align_offset(len(buf), GGUF_DEFAULT_ALIGNMENT) - len(buf)))
    buf.extend(np.zeros((n, 8), dtype=np.float32).tobytes())
    path = tmp_path / "vocab.gguf"
    path.write_bytes(bytes(buf))
    res, elapsed = _timed(path)
    assert res.verdict == "CLEAN", res.anomalies
    assert elapsed < 10.0, elapsed


def _unused_text(i: int) -> str:
    return f"<p{i}>".ljust(16, "_")


def _write_vocab_file(path: Path, n_tokens: int, n_merges: int, n_unused: int, conflict: bool = False) -> None:
    """A BPE file whose last `n_unused` tokens have the type UNUSED, written piece by piece.

    Each UNUSED text has 16 characters. With `conflict`, the last merge produces the last UNUSED token."""
    first_unused = n_tokens - n_unused

    def strings(items) -> bytes:
        return b"".join(struct.pack("<Q", len(raw)) + raw for raw in (s.encode() for s in items))

    def array_head(key: str, elem_type: int, n: int) -> bytes:
        return strings([key]) + struct.pack("<IIQ", int(GGUFValueType.ARRAY), elem_type, n)

    types = np.ones(n_tokens, dtype=np.int32)
    types[first_unused:] = 5
    with path.open("wb") as f:
        f.write(GGUF_MAGIC + struct.pack("<IQQ", 3, 1, 4))
        f.write(_pack_kv("tokenizer.ggml.model", STR, "gpt2"))
        f.write(array_head("tokenizer.ggml.tokens", STR, n_tokens))
        step = 200_000
        for start in range(0, n_tokens, step):
            ids = range(start, min(n_tokens, start + step))
            f.write(strings(f"t{i}" if i < first_unused else _unused_text(i) for i in ids))
        f.write(array_head("tokenizer.ggml.token_type", int(GGUFValueType.INT32), n_tokens))
        f.write(types.tobytes())
        f.write(array_head("tokenizer.ggml.merges", STR, n_merges))
        for start in range(0, n_merges, step):
            ids = range(start, min(n_merges, start + step))
            f.write(strings(f"t{i} t{i + 1}" for i in ids))
        if conflict:
            f.seek(-len(strings([f"t{n_merges - 1} t{n_merges}"])), os.SEEK_END)
            f.truncate()
            last = _unused_text(n_tokens - 1)
            f.write(strings([last[:2] + " " + last[2:]]))
        header = _pack_tensor_info("token_embd.weight", (8, n_tokens), int(GGMLQuantType.F32), 0)
        f.write(header)
        end = f.tell()
        f.write(b"\x00" * (align_offset(end, GGUF_DEFAULT_ALIGNMENT) - end))
        f.write(np.zeros(8 * 1024, dtype=np.float32).tobytes())
        f.truncate(f.tell() + (n_tokens - 1024) * 8 * 4)


# The child process sets a limit on its address space, the scan's extra memory included, and then scans the file.
_CHILD = """
import json, resource, sys
from gguf_radar.hf_scanner import scan_local_gguf
size = next(int(line.split()[1]) * 1024 for line in open("/proc/self/status") if line.startswith("VmSize:"))
limit = size + int(sys.argv[2])
resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
res = scan_local_gguf(sys.argv[1])
print(json.dumps([res.verdict, res.anomalies, res.error]))
"""

# The address space that a scan may add. The scan of the file at the limits adds 62 to 77 MiB to the address space
# on Python 3.10 and 3.13, with numpy 1.24 and 2.x (the peak varies with where the allocator places its blocks),
# while a scan of the 2,000,000 file whose arrays are kept in full adds about 130 MiB.
_TOKENIZER_MEMORY_BOUND = 100 * 1024 * 1024


def _scan_in_child(path: Path) -> tuple[str, list[str], str]:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    out = subprocess.run(
        [sys.executable, "-c", _CHILD, str(path), str(_TOKENIZER_MEMORY_BOUND)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    verdict, anomalies, error = json.loads(out.stdout)
    return verdict, anomalies, error


needs_linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc and limits the address space")


@needs_linux
def test_tokenizer_arrays_beyond_the_limits_are_not_kept_in_memory(tmp_path: Path) -> None:
    path = tmp_path / "huge_vocab.gguf"
    _write_vocab_file(path, 2_000_000, 2_000_000, 1000)
    verdict, anomalies, error = _scan_in_child(path)
    assert error is None
    assert verdict == "SUSPICIOUS"
    assert [a for a in anomalies if a.startswith("Tokenizer arrays not checked completely")], anomalies


@needs_linux
def test_a_vocabulary_at_the_limits_is_checked_in_full_within_the_memory_bound(tmp_path: Path) -> None:
    path = tmp_path / "vocab_at_limits.gguf"
    assert MAX_UNUSED_TOKENS * 16 == MAX_UNUSED_TOKEN_CHARS
    _write_vocab_file(path, MAX_TOKENIZER_TOKENS, MAX_TOKENIZER_MERGES, MAX_UNUSED_TOKENS, conflict=True)
    verdict, anomalies, error = _scan_in_child(path)
    assert error is None
    assert verdict == "SUSPICIOUS"
    conflicts = [a for a in anomalies if a.startswith("Tokenizer conflict:")]
    assert len(conflicts) == 1, anomalies
    assert repr(_unused_text(MAX_TOKENIZER_TOKENS - 1)) in conflicts[0]
    assert not [a for a in anomalies if a.startswith("Tokenizer arrays not checked completely")]


def test_a_folder_with_many_files_without_the_extension_scans_quickly(tmp_path: Path) -> None:
    # A folder scan reads the first four bytes of every file. Measured: about 0.3 s for 20,000 files.
    for d in range(20):
        sub = tmp_path / f"d{d:02d}"
        sub.mkdir()
        for i in range(1000):
            (sub / f"sha256-{i:04d}").write_bytes(b"{}")
    build_test_gguf(tmp_path / "d19" / "sha256-model")
    start = time.perf_counter()
    results = hf_scanner.scan_targets([str(tmp_path)])
    elapsed = time.perf_counter() - start
    assert [(Path(r.target).name, r.verdict) for r in results] == [("sha256-model", "CLEAN")]
    # Opening a file is much slower on Windows, and the bound was measured on Linux.
    if sys.platform != "win32":
        assert elapsed < 5.0, f"folder scan took {elapsed:.2f} s"


def _many_sets_and_reads(sets: int, reads: int) -> str:
    """A loop that sets one variable and one namespace attribute in `sets` parts that test the role,
    then reads both in `reads` tests."""
    body = "".join(
        f"{{% if message.role == 'r{i}' %}}{{% set k = 'r{i}' %}}{{% set ns.k = 'r{i}' %}}{{% endif %}}" for i in range(sets)
    )
    body += "".join(
        f"{{% if k == message.role %}}{{{{ 'Step {i} adds a line' }}}}{{% elif ns.k == message.role %}}{{{{ 'x' }}}}"
        "{% endif %}"
        for i in range(reads)
    )
    return "{% set k = '' %}{% set ns = namespace(k='') %}{% for message in messages %}" + body + "{% endfor %}"


def _counted_values(monkeypatch: pytest.MonkeyPatch):
    """Returns a function that analyzes a template and returns how many values of expressions the
    check asked for."""
    from gguf_radar import template_ast

    calls = 0
    original = template_ast._Reading.values

    def counted(self, *args):
        nonlocal calls
        calls += 1
        return original(self, *args)

    monkeypatch.setattr(template_ast._Reading, "values", counted)

    def count(template: str) -> int:
        nonlocal calls
        calls = 0
        template_ast.analyze_chat_template(template)
        return calls

    return count


def test_a_variable_set_and_read_many_times_is_read_in_linear_time(monkeypatch: pytest.MonkeyPatch) -> None:
    # The values of a variable are worked out once for each place in the conversation, not once for
    # every expression that reads the variable. The work is counted in the values asked for, so the
    # test does not depend on the speed of the machine: four times the size gives about four times
    # the work, where reading every set again for every read gives sixteen times.
    count = _counted_values(monkeypatch)
    small, large = count(_many_sets_and_reads(100, 100)), count(_many_sets_and_reads(400, 400))
    assert large < 6 * small
    assert large < 400 * 200


def test_a_variable_with_more_values_than_kept_is_read_in_bounded_work(monkeypatch: pytest.MonkeyPatch) -> None:
    # A variable with more values than the check keeps counts as unknown. The search for its values
    # stops at that point, so one read of it costs the same for 40 sets as for 400.
    count = _counted_values(monkeypatch)

    def one_read(sets: int) -> int:
        return count(_many_sets_and_reads(sets, 1)) - count(_many_sets_and_reads(sets, 0))

    assert one_read(400) < 2 * one_read(40)


def test_dotted_names_are_read_in_linear_work(monkeypatch: pytest.MonkeyPatch) -> None:
    # Every place where an address can start is tried once, so four times the text gives about four
    # times the work, also when every name ends in a top-level domain or none does.
    from gguf_radar import template_ast

    calls = 0
    original = template_ast._AddressPattern._at

    def counted(self, *args):
        nonlocal calls
        calls += 1
        return original(self, *args)

    monkeypatch.setattr(template_ast._AddressPattern, "_at", counted)
    for unit in (" ab.cd/x", " a-a-a-a.b-b-b.cc", " a.b.c.d.e.f.g.h.i.notatld/x:80"):
        counts = []
        for n in (5000, 20000):
            calls = 0
            template_ast._scan_text_rules(unit * n, template_ast._RuleFindings([]))
            counts.append(calls)
        assert counts[1] < 5 * max(counts[0], 1)
        assert counts[1] <= 4 * 20000 * 3


def test_a_long_text_of_dotted_names_scans_quickly() -> None:
    # About ten times the time measured on a development machine.
    from gguf_radar import template_ast

    start = time.perf_counter()
    template_ast._scan_text_rules(" ab.cd/x" * 125000, template_ast._RuleFindings([]))
    assert time.perf_counter() - start < 20.0
