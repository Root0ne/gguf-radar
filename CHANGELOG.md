# Changelog

All notable changes to this project are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- The template rule in `rules/gguf_supply_chain_threats.yar` no longer contains two indicators from test repositories.
- `zip()` calls in the rebuild code check that their inputs have the same length.

### Added

- Continuous integration with linting, tests on Python 3.10 to 3.13, a YARA compile check and a package build.
- Security policy, contributing guide, code of conduct, issue and pull request templates, citation file.

## [0.1.0] - 2026-11-27

### Added

- `scan` for local GGUF files, folders, Hugging Face repositories, file links and target lists, with JSON output.
- Static chat template audit for GGUF files and for `tokenizer_config.json`, `chat_template.json` and `chat_template.jinja`.
- Detection of bytes after the last tensor, non-zero alignment padding, zero-scale block data and negative-zero scales.
- `sanitize` for a canonical rebuild of GGUF files with identical dequantized weights.
- YARA rules.

[Unreleased]: https://github.com/Root0ne/gguf-radar/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Root0ne/gguf-radar/releases/tag/v0.1.0
