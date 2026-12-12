<p align="center">
  <img alt="GGUF Radar" src="https://raw.githubusercontent.com/Root0ne/gguf-radar/main/assets/gguf-radar-logo.svg" width="282">
</p>

<p align="center">
  <a href="https://github.com/Root0ne/gguf-radar/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Root0ne/gguf-radar/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/Root0ne/gguf-radar/releases"><img alt="Release" src="https://img.shields.io/github/v/release/Root0ne/gguf-radar"></a>
  <a href="https://pypi.org/project/gguf-radar/"><img alt="PyPI" src="https://img.shields.io/pypi/v/gguf-radar"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <a href="https://github.com/Root0ne/gguf-radar/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
</p>

# GGUF Radar

GGUF Radar checks LLM model files for hidden malware and poisoned chat templates. It never runs the model or its template. If it finds something in a GGUF file, it can also build a clean copy of that file with the same model weights.

It works on GGUF files on your disk and on models hosted on Hugging Face. For Hugging Face models it downloads only the small parts it needs, so a scan takes seconds even for very large models. It also checks the chat templates of Safetensors and PyTorch models.

## Why this matters

A GGUF file holds the model weights and a chat template, which is a small program that formats every conversation before the model reads it. Attackers have used both. They hide programs after the end of the weights, where model loaders never look, and they change the chat template so that the model tells the user to run a command or tells a coding agent to download a script. These attacks are described in [this research post](https://malspark.com/blog/malicious-gguf-models-hugging-face/).

## Install

GGUF Radar needs Python 3.10 or newer.

```bash
pip install gguf-radar
```

To install from the repository instead, run `pip install git+https://github.com/Root0ne/gguf-radar`.

## Quick start

Check a file on your disk:

```bash
gguf-radar scan ./model.gguf
```

Check a model on Hugging Face:

```bash
gguf-radar scan Qwen/Qwen2.5-0.5B-Instruct-GGUF
```

Build a clean copy of a file:

```bash
gguf-radar sanitize suspicious.gguf -o clean.gguf
```

Compare the chat template of a GGUF file with the template of the original model:

```bash
gguf-radar compare-template ./model.gguf --base Qwen/Qwen2.5-0.5B-Instruct
```

Save the chat template of a GGUF file as text, to read it or to compare it with another one:

```bash
gguf-radar extract-template ./model.gguf template.txt
```

The template is saved with the same bytes that the file stores, and it is never run. Without an output name, it goes to `<model>.chat_template.txt` in the current folder. Extra templates, such as the one for tool calling, go to their own files next to it. A file that exists is not replaced unless you pass `--force`. Use `--print` to show the template on screen. This command does not check the template: use `scan` for that.

## Results

Every scan ends with one of these verdicts.

| Verdict | What it means |
| --- | --- |
| `CLEAN` | Every check ran on the whole file and found nothing. |
| `INCOMPLETE` | Nothing was found, but a part was not checked. The output says which part. |
| `SUSPICIOUS` | Something unusual was found. A person should look at it. |
| `MALICIOUS` | The file shows a pattern used in real attacks. Do not use it. |
| `ERROR` | The file or the repository could not be read. |

`CLEAN` means that every check ran on the whole file. A scan of a Hugging Face model does not download the weights, so it ends with `INCOMPLETE` when nothing is found. Download the file and scan it on your disk to check it completely.

The command exits with code `0` for `CLEAN`, `2` for `SUSPICIOUS` or `MALICIOUS`, `1` for `ERROR` and `3` for `INCOMPLETE`, so it can stop a CI pipeline. With `--accept-incomplete`, `INCOMPLETE` gives code `0`.

## Documentation

- [Getting started](https://github.com/Root0ne/gguf-radar/blob/main/docs/getting-started.md)
- [Scanning files and Hugging Face models](https://github.com/Root0ne/gguf-radar/blob/main/docs/scanning.md)
- [Building a clean copy](https://github.com/Root0ne/gguf-radar/blob/main/docs/sanitizing.md)
- [Comparing a chat template with the original model](https://github.com/Root0ne/gguf-radar/blob/main/docs/comparing-templates.md)
- [Understanding the results](https://github.com/Root0ne/gguf-radar/blob/main/docs/results.md)
- [How the checks work](https://github.com/Root0ne/gguf-radar/blob/main/docs/how-it-works.md)
- [Using GGUF Radar in CI and in Python](https://github.com/Root0ne/gguf-radar/blob/main/docs/ci-and-python.md)
- [Limitations](https://github.com/Root0ne/gguf-radar/blob/main/docs/limitations.md)

The YARA rules for the attacks in the research post are in [`rules/`](https://github.com/Root0ne/gguf-radar/blob/main/rules/gguf_supply_chain_threats.yar).

## Contributing and security

Bug reports, missed detections and false alarms are welcome as [issues](https://github.com/Root0ne/gguf-radar/issues/new/choose). Please read [`CONTRIBUTING.md`](https://github.com/Root0ne/gguf-radar/blob/main/CONTRIBUTING.md) before you open a pull request. If you find a security problem in GGUF Radar itself, please report it privately as described in [`SECURITY.md`](https://github.com/Root0ne/gguf-radar/blob/main/SECURITY.md).

## License

The code is released under the [MIT License](https://github.com/Root0ne/gguf-radar/blob/main/LICENSE). The logo, the documentation and the YARA rules are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as described in [`LICENSE-ASSETS`](https://github.com/Root0ne/gguf-radar/blob/main/LICENSE-ASSETS). Both licenses only ask that you keep the credit to @Root0ne.
