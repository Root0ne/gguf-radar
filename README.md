<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gguf-radar-logo-white.svg">
    <img alt="GGUF Radar" src="assets/gguf-radar-logo-black.svg" width="282">
  </picture>
</p>

# GGUF Radar

**Finds poisoned chat templates and hidden payloads in LLM models, without running them, and rebuilds clean GGUF files with the weights unchanged.**

GGUF Radar checks local `.gguf` files, Hugging Face model links and the chat template files of Safetensors and PyTorch models.

## What It Covers

| Model format | Poisoned chat template | Payload hidden in the model file |
| --- | --- | --- |
| GGUF (`.gguf`) | Yes, `tokenizer.chat_template` inside the file | Yes, bytes after the last tensor, padding, zero-scale blocks, ZIP polyglots; clean rebuild with `sanitize` |
| Safetensors and PyTorch models | Yes, `tokenizer_config.json`, `chat_template.json` and `chat_template.jinja` | Not needed: the `safetensors` loader rejects a file with appended bytes |

## Key Capabilities

- **Local auditing and directory scanning:** Scans single `.gguf` files, template files, or whole model folders for trailing EOF overlays (raw PE, raw-Deflate, ZIP polyglots), non-zero `general.alignment` padding slack, inter-tensor gaps, IEEE-754 negative-zero (`0x8000`) dead quantization blocks (`Q8_0` and `Q4_K`), duplicate metadata keys, and malicious `tokenizer.chat_template` directives.
- **Zero-download Hugging Face scanning (single link or batch list):** Inspects remote Hugging Face repositories and direct `.gguf` URLs using adaptive HTTP `Range` requests, fetching only the GGUF header, alignment gap, and trailing EOF bytes without downloading multi-gigabyte model weights. Also audits the chat template files of Safetensors and PyTorch repositories (`tokenizer_config.json`, `chat_template.json`, `chat_template.jinja`). A gated repository whose template cannot be read is reported as `ERROR`, never as `CLEAN`.
- **Works with or without a Hugging Face API token:** Public Hugging Face models scan out of the box with no API key. Supply `--token` or `HF_TOKEN` when scanning gated/private repositories or large batches requiring higher rate limits.
- **Lossless CDR sanitization (`sanitize`):** Deterministically rebuilds local GGUF files to canonical 32-byte alignment, zeroes all header and inter-tensor slack, strips trailing EOF overlays and ZIP polyglots, normalizes `0x8000` scales to `+0.0`, wipes dead zero-scale quant bytes with exact zero weight distortion (`max |dW| = 0.0`), and optionally replaces or strips untrusted chat templates.
- **Production YARA rules included:** Ready-to-deploy detection rules for SOC and CI/CD pipelines under [`rules/gguf_supply_chain_threats.yar`](rules/gguf_supply_chain_threats.yar).

## Installation

Requires Python 3.10 or newer (`numpy` and `jinja2` are the only runtime dependencies).

```bash
git clone https://github.com/Root0ne/gguf-radar.git
cd gguf-radar
pip install .
```

Or run directly from the repository without installing:

```bash
pip install -r requirements.txt
PYTHONPATH=src python3 -m gguf_radar --help
```

## Quick Start

### 1. Scan a Local `.gguf` File or Directory

```bash
# Scan a single local GGUF model
gguf-radar scan ./model.gguf

# Recursively scan every .gguf file in a directory
gguf-radar scan ./models/
```

### 2. Scan a Single Hugging Face Model (No API Key Required)

All common Hugging Face URL formats and `owner/repo` identifiers are supported:

```bash
# Scan all GGUF files in a public Hugging Face repository (no token needed)
gguf-radar scan https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF

# Scan a specific GGUF file link directly
gguf-radar scan https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/main/qwen2.5-0.5b-instruct-q4_k_m.gguf

# Bare owner/repo shorthand
gguf-radar scan Qwen/Qwen2.5-0.5B-Instruct-GGUF
```

### 3. Scan a List of Hugging Face Models (With or Without API Token)

Create a plain-text list file (see [`examples/targets.txt`](examples/targets.txt)) with one URL, `owner/repo` ID, or local path per line (`#` comments and blank lines are ignored):

```text
https://huggingface.co/owner/model-a
https://huggingface.co/owner/model-b/blob/main/weights-Q4_K_M.gguf
owner/model-c
./local-models/candidate.gguf
```

Run a batch scan without an API key, or pass your optional Hugging Face API token via `--token` or `HF_TOKEN`:

```bash
# Unauthenticated batch scan (public models)
gguf-radar scan --list targets.txt --workers 6

# Authenticated batch scan via CLI flag (higher rate limits & private/gated repos)
gguf-radar scan --list targets.txt --token hf_your_token_here

# Authenticated batch scan via environment variable + JSON output for CI/SOC
HF_TOKEN=hf_your_token_here gguf-radar scan --list targets.txt --json report.json
```

You can also pass multiple targets directly on the command line:

```bash
gguf-radar scan ./local.gguf https://huggingface.co/owner/model-a https://huggingface.co/owner/model-b
```

### 4. Lossless CDR Sanitization of a Local GGUF Model

```bash
# Canonicalize alignment, wipe slack & dead blocks, and strip any trailing EOF overlay
gguf-radar sanitize suspicious.gguf -o clean.gguf

# Sanitize the container and replace an untrusted embedded chat_template
gguf-radar sanitize suspicious.gguf -o clean.gguf --replace-template verified_template.jinja

# Sanitize the container and strip tokenizer.chat_template completely
gguf-radar sanitize suspicious.gguf -o clean.gguf --strip-template
```

## Verdicts and Exit Codes

`gguf-radar` is designed to drop directly into CI/CD pipelines and model-ingestion gateways:

| Verdict | Exit code | Meaning |
| --- | ---: | --- |
| `CLEAN` | `0` | No malicious templates, trailing overlays, hidden slack, or dead-block payloads detected |
| `SUSPICIOUS` / `MALICIOUS` | `2` | One or more critical or suspicious findings detected across scanned targets |
| `ERROR` | `1` | Input path error, unsupported format, HTTP/authentication error, or invalid arguments |

## What `gguf-radar` Checks

1. **Static Jinja2 AST Template Audit:** Parses `tokenizer.chat_template` (and `tokenizer_config.json`) without evaluating template code to flag self-extracting PowerShell file-I/O loaders (`IO.File::OpenRead`, `DeflateStream`, `WriteAllBytes`, `Start-Process`), hidden agentic `[SYSTEM DIRECTIVE]` tool hijacks, covert script-poisoning silence rules, conditional content-triggered logic bombs, and classic Python Jinja2 SSTI gadgets.
2. **Exact Tensor-EOF Boundary Verification:** Computes `expected_eof` directly from the GGUF header and tensor descriptor table, detecting appended raw PE executables, headerless raw-Deflate streams, and `GGUF + ZIP` polyglot archives regardless of trailing zero padding.
3. **Alignment Padding and Inter-Tensor Slack Inspection:** Checks whether bytes between the tensor directory and tensor data (or between tensors) contain hidden non-zero data rather than blocking legitimate large alignment values blindly.
4. **Zero-Scale Dead-Block Steganography Detection:** Scans `Q8_0` and `Q4_K` tensors for IEEE-754 negative-zero (`0x8000`) scales and hidden non-zero payload bytes stored inside zero-scale blocks (`d == 0`).

## Running Tests

```bash
pip install -e ".[dev]"
pytest -v
```

## License

The source code is released under the MIT License, see [`LICENSE`](LICENSE). The logo, the documentation and the YARA rules are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), see [`LICENSE-ASSETS`](LICENSE-ASSETS). Both only ask that credit to @Root0ne is kept.
