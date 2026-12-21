# Test copies of chat templates from llama.cpp

`models__templates__Apriel-1.6-15b-Thinker-fixed.jinja` and
`models__templates__CohereForAI-c4ai-command-r-plus-tool_use.jinja` are unmodified copies of
`models/templates/Apriel-1.6-15b-Thinker-fixed.jinja` and
`models/templates/CohereForAI-c4ai-command-r-plus-tool_use.jinja` in https://github.com/ggml-org/llama.cpp at
commit 9c003a97ab34a69cc49243f9b02014038205ffae. The file name is the path in that repository with
`/` replaced by `__`. The repository states the MIT License, and a copy of that licence is in
`LICENSE` in this folder.

The first is used by `tests/test_prefilled_response.py` and the second by
`tests/test_template_positions.py`, which check that the hashes in `src/gguf_radar/known_templates.py`
match these texts. The package itself stores only the hash.
