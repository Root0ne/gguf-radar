# Test copy of the Seed-OSS chat template

`chat_template.jinja` is an unmodified copy of the file of the same name in
https://huggingface.co/ByteDance-Seed/Seed-OSS-36B-Instruct at revision
811c816cef800da6502fd2d8c6e2f133a62d8e91. The repository states the Apache License 2.0, and a copy
of that licence is in `LICENSE` in this folder.

It is used only by `tests/test_prefilled_response.py`, which checks that the hash in
`src/gguf_radar/known_templates.py` matches this text. The package itself stores only the hash.
