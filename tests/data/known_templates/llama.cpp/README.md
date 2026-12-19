# Test copy of a chat template from llama.cpp

`models__templates__Apriel-1.6-15b-Thinker-fixed.jinja` is an unmodified copy of
`models/templates/Apriel-1.6-15b-Thinker-fixed.jinja` in https://github.com/ggml-org/llama.cpp at
commit 9c003a97ab34a69cc49243f9b02014038205ffae. The file name is the path in that repository with
`/` replaced by `__`. The repository states the MIT License, and a copy of that licence is in
`LICENSE` in this folder.

It is used only by `tests/test_prefilled_response.py`, which checks that the hash in
`src/gguf_radar/known_templates.py` matches this text. The package itself stores only the hash.
