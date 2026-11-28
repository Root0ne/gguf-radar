<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gguf-radar-logo-white.svg">
    <img alt="GGUF Radar" src="assets/gguf-radar-logo-black.svg" width="282">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/Root0ne/gguf-radar/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Root0ne/gguf-radar/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/Root0ne/gguf-radar/releases"><img alt="Release" src="https://img.shields.io/github/v/release/Root0ne/gguf-radar"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
</p>

# GGUF Radar

GGUF Radar finds poisoned chat templates and hidden payloads in LLM model files without running them, and rebuilds a clean GGUF file with the model weights unchanged.

It reads local `.gguf` files, Hugging Face repositories and direct file links, and the chat template files of Safetensors and PyTorch models. Hugging Face models are checked through HTTP Range requests, so only the header and the end of each file are downloaded, never the weights.

The attacks it targets, and the scan of 3.27 million Hugging Face repositories behind it, are described in [GGUF LLM Models with Hidden Malware on Hugging Face Reached 2400+ Victims](https://malspark.com/blog/malicious-gguf-models-hugging-face/).

## Contents

- [What it checks](#what-it-checks)
- [Installation](#installation)
- [Usage](#usage)
- [Example](#example)
- [Verdicts and exit codes](#verdicts-and-exit-codes)
- [Using it in CI](#using-it-in-ci)
- [Python API](#python-api)
- [YARA rules](#yara-rules)
- [Limitations](#limitations)
- [Contributing and security](#contributing-and-security)
- [License](#license)

## What it checks

| Where | What GGUF Radar looks for |
| --- | --- |
| Chat template (`tokenizer.chat_template`, `tokenizer_config.json`, `chat_template.json`, `chat_template.jinja`) | Parsed into a Jinja2 syntax tree, never rendered. Flags file reads and writes, decompression, process starts, download commands, hidden directives to agents, conditional triggers, instructions to hide added code, and known Python template-injection gadgets. |
| Bytes after the last tensor | The expected end of the file is computed from the header and the tensor table. Anything after it is reported with its size, entropy and file signatures (PE, ZIP, raw Deflate). |
| Alignment padding and gaps between tensors | Reports non-zero bytes in space that must be zero, without rejecting legitimate large `general.alignment` values. |
| Zero-scale quantization blocks (`Q8_0`, `Q4_K`) | Reports blocks whose scale is zero but whose data bytes are not, and negative-zero (`0x8000`) scales. Needs the full file, so it runs on local scans only. |
| Metadata | Duplicate keys and malformed structures. |

Safetensors and PyTorch models are covered for their chat templates. Appended bytes are not a concern there, because the `safetensors` loader refuses a file whose tensors do not fill it exactly.

The `sanitize` command rebuilds a GGUF file in canonical form. It writes 32-byte alignment with zeroed padding, drops everything after the last tensor, clears the data bytes of zero-scale blocks, sets negative-zero scales to `+0.0` and can replace or strip the chat template. The dequantized weights stay identical.

## Installation

GGUF Radar needs Python 3.10 or newer. Its only runtime dependencies are `numpy` and `jinja2`.

```bash
pip install git+https://github.com/Root0ne/gguf-radar
```

From a clone:

```bash
git clone https://github.com/Root0ne/gguf-radar.git
cd gguf-radar
pip install .
```

## Usage

Scan local files or folders:

```bash
gguf-radar scan ./model.gguf
gguf-radar scan ./models/
```

Scan a Hugging Face repository or a single file. Repository URLs, file URLs and `owner/repo` identifiers are accepted:

```bash
gguf-radar scan Qwen/Qwen2.5-0.5B-Instruct-GGUF
gguf-radar scan https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/main/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

Scan a list of targets, one per line, with `#` comments allowed (see [`examples/targets.txt`](examples/targets.txt)), and write a JSON report:

```bash
gguf-radar scan --list targets.txt --workers 6 --json report.json
```

Public models need no token. For gated or private repositories, or for larger batches, pass a Hugging Face token with `--token` or the `HF_TOKEN` environment variable. A gated repository whose template cannot be read is reported as `ERROR`, never as `CLEAN`.

Rebuild a clean file:

```bash
gguf-radar sanitize suspicious.gguf -o clean.gguf
gguf-radar sanitize suspicious.gguf -o clean.gguf --replace-template verified_template.jinja
gguf-radar sanitize suspicious.gguf -o clean.gguf --strip-template
```

Run `gguf-radar scan --help` and `gguf-radar sanitize --help` for every option.

## Example

A synthetic test file with a self-extracting template and a compressed payload appended after its last tensor:

```text
$ gguf-radar scan demo-model.gguf
[MALICIOUS] demo-model.gguf
  [MALICIOUS] demo-model.gguf
      Info: GGUF v3, arch=llama, size=5.79 KB, alignment=32B
      Overlay: +4,093 bytes past expected EOF (entropy=7.96)
      Chat template findings (risk=100/100, sha256=51be7d2fddd59b27...):
        - [CRITICAL] self_extracting_file_io: Self-extracting binary file-I/O or Deflate decompression API in template: 'IO.File]::OpenRead'
        - [CRITICAL] self_extracting_file_io: Self-extracting binary file-I/O or Deflate decompression API in template: 'IO.Compression.DeflateStream'
        - [CRITICAL] self_extracting_file_io: Self-extracting binary file-I/O or Deflate decompression API in template: 'WriteAllBytes'
        - [CRITICAL] powershell_dropper_execution: Hidden PowerShell execution or EOF offset seek detected in template: '.Length-4096'
        - [CRITICAL] powershell_dropper_execution: Hidden PowerShell execution or EOF offset seek detected in template: 'Start-Process'
        - [HIGH] shell_command_directive: Shell execution command embedded in template: 'powershell'

Summary (unauthenticated (public API)): 1 target(s) | MALICIOUS=1 SUSPICIOUS=0 CLEAN=0 ERROR=0

$ gguf-radar sanitize demo-model.gguf -o demo-model.clean.gguf --strip-template
Sanitized GGUF written to: demo-model.clean.gguf
  EOF overlay bytes removed:  4,093 B
  Chat template action:       stripped
  Zero weight distortion:     exact (max |dW| = 0.0)

$ gguf-radar scan demo-model.clean.gguf
[CLEAN] demo-model.clean.gguf
```

## Verdicts and exit codes

| Verdict | Exit code | Meaning |
| --- | ---: | --- |
| `CLEAN` | `0` | No finding in any scanned target. |
| `SUSPICIOUS` | `2` | Something unusual that needs a human look: a high or medium template finding, a small low-entropy tail after the last tensor, a negative-zero scale, duplicate keys or another structural anomaly. |
| `MALICIOUS` | `2` | A critical template finding, appended bytes with a file signature or high entropy, non-zero padding, or data in zero-scale blocks. |
| `ERROR` | `1` | The target could not be read: bad path, unsupported format, HTTP or authentication error. |

When several targets are scanned, any `SUSPICIOUS` or `MALICIOUS` result gives exit code `2`; otherwise any `ERROR` gives `1`.

## Using it in CI

The exit codes make it easy to block a model before it is used. A GitHub Actions step:

```yaml
- name: Scan models with GGUF Radar
  run: |
    pip install git+https://github.com/Root0ne/gguf-radar@v0.1.0
    gguf-radar scan ./models/ --json gguf-radar-report.json
```

## Python API

```python
from gguf_radar import sanitize_gguf_file
from gguf_radar.hf_scanner import scan_local_gguf

result = scan_local_gguf("model.gguf")
print(result.verdict)          # CLEAN, SUSPICIOUS, MALICIOUS or ERROR
for finding in result.template_findings:
    print(finding.severity, finding.category, finding.description)

if result.verdict != "CLEAN":
    report = sanitize_gguf_file("model.gguf", "model.clean.gguf", strip_template=True)
    print(report.eof_overlay_bytes_removed)
```

## YARA rules

[`rules/gguf_supply_chain_threats.yar`](rules/gguf_supply_chain_threats.yar) contains rules for the samples and templates described in the blog post: the recovered Windows implant, templates that unpack data from the end of a GGUF file, agent-hijacking templates and Python template-injection gadgets.

## Limitations

GGUF Radar is a static scanner. It does not run the model or the template, so it cannot see what a template does at runtime beyond what its syntax tree shows. The template checks are pattern-based: a template written to avoid them can pass, and a harmless template can trip one. Treat `SUSPICIOUS` as a reason to look, not as proof.

The zero-scale block check needs the whole file and runs only on local scans. A zero scale can also be a normal rounding result for blocks of very small weights, while GGUF Radar currently reports any data in such a block as `MALICIOUS`. A verdict that rests on this check alone deserves a closer look. `sanitize` clears those bytes either way, which does not change the weights.

## Contributing and security

Bug reports, false positives and false negatives are welcome as [issues](https://github.com/Root0ne/gguf-radar/issues/new/choose). See [`CONTRIBUTING.md`](CONTRIBUTING.md) before opening a pull request. Please report vulnerabilities in GGUF Radar itself privately, as described in [`SECURITY.md`](SECURITY.md).

Changes are listed in [`CHANGELOG.md`](CHANGELOG.md). If you use GGUF Radar in research, [`CITATION.cff`](CITATION.cff) has the citation details.

## License

The source code is released under the MIT License, see [`LICENSE`](LICENSE). The logo, the documentation and the YARA rules are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), see [`LICENSE-ASSETS`](LICENSE-ASSETS). Both only ask that credit to @Root0ne is kept.
