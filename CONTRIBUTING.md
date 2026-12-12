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
- A change that adds work per metadata entry, per template or per tensor needs a bound on the work. `tests/test_performance.py` holds scan-time tests. The tests of the limits on templates compare a scan with the limits to a scan without them, and the others use absolute bounds that are several times the time on a development machine. Add a case there when you add such work.
- Keep runtime dependencies to `numpy` and `jinja2`.
- If a change affects how GGUF Radar is used or what it reports, update the matching page in `docs/`.
- Add a line to `CHANGELOG.md` under "Unreleased".

## Check against clean public models

The unit tests use small synthetic files. Both false positives that reached a release were found only with the output of real quantizers, so a second check scans known clean public models and fails if any of them is not `CLEAN`.

- `scripts/clean_models_remote.txt` lists Hugging Face repositories, each pinned to a commit. They are scanned without a download, which covers the chat template check, the data after the last tensor and the padding.
- `scripts/clean_models_files.txt` lists single GGUF files, each pinned to a commit and a SHA-256 hash. They are downloaded completely and scanned as local files, which also runs the zero-scale block check. The files together hold seventeen of the block types that this check inspects.

Run it from the repository root, after `pip install -e .`:

```bash
python scripts/check_clean_models.py --cache-dir /path/with/4GB/free
```

The download is about 3.7 GB. A file that is already in the cache directory with the right hash is not downloaded again. `--skip-remote` and `--skip-files` run only one of the two parts. The script prints one line for each target and the findings of every target that is not `CLEAN`. It exits with code 1 if any target is not `CLEAN` or cannot be read.

The `Clean models` workflow runs the script every week, on request and in pull requests that change `src/` or these files. It is a separate workflow, so a network problem on Hugging Face does not block an ordinary pull request. If a model on the list is reported as not `CLEAN`, treat it as a possible false positive. Open an issue with the output instead of removing the model from the list.

To add a model, scan it first, use the hash of the commit that you scanned and add it only if the result is `CLEAN` for a downloaded file, or `INCOMPLETE` without any finding for a repository that is scanned without a download. Use only public repositories that need no token.

## Branches

- `main` is the default branch and holds released versions only. It changes when a release is made, by merging `dev` into `main` and tagging the release.
- `dev` is the development branch. Every pull request targets `dev`. If a pull request is opened against `main`, the maintainer changes its target to `dev`.

Start your branch from `dev`. If you install from a clone of `dev`, you get changes that are not released yet. The released version is on `main` and on PyPI.

## Releases

The maintainer makes a release in these steps.

1. Set the new version in `pyproject.toml`, `src/gguf_radar/__init__.py`, the `USER_AGENT` in `src/gguf_radar/hf_scanner.py`, `CITATION.cff` and the pinned install examples in `docs/`, and move the "Unreleased" entries of `CHANGELOG.md` under the new version, in a pull request to `dev`.
2. Run the `Clean models` workflow on `dev` and wait for it to pass.
3. Open a pull request from `dev` to `main` and merge it with a merge commit. If `main` carries a revert of a change that is on `dev`, that revert must be reverted on the release branch before `dev` is merged, or the change will be missing from the release.
4. The `Tag release` workflow sees the new version on `main`, tags the merge commit as `v` followed by the version and starts the `Release` workflow. If it does not run, tag the merge commit by hand and push the tag.

The `Release` workflow checks that the tag is on `main` and matches the version, runs the tests, builds the packages, attests them and attaches them to a GitHub release together with their SHA-256 hashes. After the maintainer approves the `pypi` environment, it uploads the same packages to PyPI with trusted publishing, so no API token is stored anywhere. You can check a downloaded package with `gh attestation verify <file> --repo Root0ne/gguf-radar`.

The actions in the workflows are pinned to commit hashes. Dependabot proposes their updates.

## Pull requests

Open the pull request against `dev`. Keep each pull request to one change, describe how it was tested and fill in the checklist. CI runs the linter, the tests on Python 3.10 to 3.13, a YARA compile check and a package build.

## Code of conduct

This project follows the [Code of Conduct](CODE_OF_CONDUCT.md).
