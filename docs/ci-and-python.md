# Using GGUF Radar in CI and in Python

## Blocking a model in CI

`gguf-radar scan` exits with code `2` when it flags a target, so a CI job fails as soon as a suspicious or malicious model appears. It exits with code `3` when nothing was found but a part was not checked, and with code `0` only when every target is `CLEAN`. This GitHub Actions step scans a folder of models and keeps the report:

```yaml
- name: Scan models with GGUF Radar
  run: |
    pip install gguf-radar==0.2.0
    gguf-radar scan ./models/ --json gguf-radar-report.json

- name: Keep the report
  if: always()
  uses: actions/upload-artifact@v7
  with:
    name: gguf-radar-report
    path: gguf-radar-report.json
```

Pin a version, as in the example, so that a new version cannot change your results without notice.

To check models that you download from Hugging Face, list them in a text file and pass it with `--list`. A scan of a Hugging Face model does not download the weights, so its best result is `INCOMPLETE` with exit code `3`. Add `--accept-incomplete` to let the job pass with such results. Store your Hugging Face token as a secret and expose it as `HF_TOKEN` if any of the models are private or gated.

## Using GGUF Radar from Python

The same checks are available as functions:

```python
from gguf_radar import sanitize_gguf_file
from gguf_radar.hf_scanner import scan_local_gguf

result = scan_local_gguf("model.gguf")
print(result.verdict)
for entry in result.not_checked:
    print(entry["part"], entry["status"], entry["reason"])

for finding in result.template_findings:
    print(finding.severity, finding.category, finding.description)

if result.verdict != "CLEAN":
    report = sanitize_gguf_file("model.gguf", "model.clean.gguf", strip_template=True)
    print(report.eof_overlay_bytes_removed)
```

`scan_targets` accepts the same mix of paths and Hugging Face addresses as the command line and returns one result for each target.

`extract_unused_rows` returns the rows of `token_embd.weight` that belong to [tokens of type UNUSED](how-it-works.md#tokens-of-type-unused), as raw bytes in the format of the tensor, by token id. It reads only the metadata and these rows, and it decodes and runs nothing. A file with more than 1,048,576 token types is refused with `ValueError`.

```python
from gguf_radar.unused_tokens import extract_unused_rows

rows = extract_unused_rows("model.gguf")
for token_id, raw in rows.items():
    print(token_id, len(raw), raw[:16].hex())
```

## YARA rules

The file `rules/gguf_supply_chain_threats.yar` contains YARA rules for the attacks described in the research post. They match the recovered Windows program, templates that unpack data from the end of a GGUF file, templates that give hidden orders to coding agents, and Python template-injection patterns. You can load them into any tool that reads YARA rules.
