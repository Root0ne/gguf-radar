# Contributing to GGUF Radar

Thank you for helping. Bug reports, false positives and false negatives are as useful as code, so please open an issue with the matching template first if you are not sure where to start.

## Development setup

```bash
git clone https://github.com/Root0ne/gguf-radar.git
cd gguf-radar
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check src tests
```

## Guidelines for changes

- Keep GGUF Radar static. It must never render a chat template or run anything it finds in a model file.
- `sanitize` must leave the dequantized weights identical, and its default must remove every byte that can carry hidden data. Options that keep such bytes must be opt-in.
- A change to detection comes with a test. Build the input with the fixtures in `gguf_radar.cdr.build_test_gguf`, or add a small synthetic file under `tests/fixtures/`. Do not commit real malware, real payloads or full model files.
- Lowering a verdict, for example from `MALICIOUS` to `SUSPICIOUS`, needs a test for the benign case and a test showing that the malicious case is still caught.
- Keep runtime dependencies to `numpy` and `jinja2`.
- If a change affects how GGUF Radar is used or what it reports, update the matching page in `docs/`.
- Add a line to `CHANGELOG.md` under "Unreleased".

## Pull requests

Keep each pull request to one change, describe how it was tested and fill in the checklist. CI runs the linter, the tests on Python 3.10 to 3.13, a YARA compile check and a package build.

## Code of conduct

This project follows the [Code of Conduct](CODE_OF_CONDUCT.md).
