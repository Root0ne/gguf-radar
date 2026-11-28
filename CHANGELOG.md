# Changelog

All notable changes to this project are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

- A Windows program hidden in zero-scale bytes is now found even when many `MZ` byte pairs that are not programs come before it.

## [0.1.1] - 2026-11-28

### Fixed

- Clean models are no longer reported as `MALICIOUS` because of bytes under zero scales. The quantizer leaves such bytes behind when a very small scale rounds to zero, which happens in models with pruned, untrained or very small weights. These blocks are now counted and shown as a note, and they do not change the verdict. Thanks to @zachisfine for the report and the analysis in #1.

### Changed

- Zero-scale bytes now give `MALICIOUS` only when they contain a known file signature or readable text. They give `SUSPICIOUS` when a `Q8_0` block cannot have been written by the quantizer or when a stretch of 4096 bytes is as flat as encrypted data.
- The JSON report has the new fields `zero_scale_data_blocks`, `zero_scale_content` and `zero_scale_tensors`. The field `dead_block_payloads` now counts only the blocks whose bytes do not look like quantizer output.
- The template rule in `rules/gguf_supply_chain_threats.yar` no longer contains two indicators from test repositories.
- The rebuild code now checks that the lists it pairs up have the same length.

### Added

- Continuous integration with linting, tests on Python 3.10 to 3.13, a YARA compile check and a package build.
- A user guide in `docs/`, a security policy, a contributing guide, a code of conduct, issue and pull request templates and a citation file.
- The `sanitize` summary now says that the model weights are unchanged instead of printing a measured value that was never computed.

## [0.1.0] - 2026-11-27

### Added

- `scan` for local GGUF files, folders, Hugging Face repositories, file links and target lists, with JSON output.
- Static chat template audit for GGUF files and for `tokenizer_config.json`, `chat_template.json` and `chat_template.jinja`.
- Detection of bytes after the last tensor, non-zero alignment padding, zero-scale block data and negative-zero scales.
- `sanitize` for a canonical rebuild of GGUF files with identical dequantized weights.
- YARA rules.

[Unreleased]: https://github.com/Root0ne/gguf-radar/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/Root0ne/gguf-radar/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/Root0ne/gguf-radar/releases/tag/v0.1.0
