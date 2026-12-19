# Test copies of the LiquidAI audio-model chat templates

The three `.jinja` files are unmodified copies of `chat_template.jinja` from these repositories:

- `d1-omni-2b__chat_template.jinja`: https://huggingface.co/LiquidAI/d1-Omni-2B at revision
  a0b7ef8eb06a45718a171cf08ac774a5d34432b8.
- `lfm3-omni-2b__chat_template.jinja`: https://huggingface.co/LiquidAI/LFM3-Omni-2B at revision
  ce2458cbce4ad970f92032ed94e3d18d30b04f9c.
- `lfm3-omni-2b-head__chat_template.jinja`: https://huggingface.co/LiquidAI/LFM3-Omni-2B at revision
  481be81f08f3a8f6bec402b3f413a8f07fa9f660.

Both repositories state the LFM Open License v1.0 and carry the same licence text. Its section 4
allows redistribution of copies of the Work in source form if the recipients get a copy of the
licence, and a copy is in `LICENSE` in this folder. The files are not modified.

They are used only by `tests/test_known_lfm_omni.py`, which checks that the hashes in
`src/gguf_radar/known_templates.py` match these texts. The package itself stores only the hashes.
