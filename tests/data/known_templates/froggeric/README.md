# Test copies of the froggeric Qwen fixed chat templates

These files are unmodified copies of chat templates from
https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates at revision
855bffc49448e299789730ff92c9b8d834d6cc14. The repository states the Apache License 2.0, and a copy
of that licence is in `LICENSE` in this folder. The upstream README names Frédéric Guigand
(@froggeric) for the template fixes, Juan Calderon-Perez (@g-a-b-y), Gabriel Devenyi (@gdevenyi) and
barubary (spiritbuun) as contributors, and Alibaba Cloud (Qwen team) for the original models, and
states "Apache-2.0, inherited from Qwen". The file name is the path in that repository with
`/` replaced by `__`.

They are used only by `tests/test_known_templates.py`, which checks that the hashes in
`src/gguf_radar/known_templates.py` match these texts. The package itself stores only the hashes.
