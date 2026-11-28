# Limitations

GGUF Radar checks the structure of a model file and the text of its chat template. It never runs either of them. This keeps your machine safe, but it also means that some problems are out of its reach.

**The template check looks for known patterns.** A template written carefully to avoid those patterns can pass, and a harmless template can sometimes match one. Treat a `SUSPICIOUS` verdict as a reason to read the template, not as proof of an attack.

**GGUF Radar does not check what the model has learned.** A model can be trained to give harmful answers without any change to its file structure or its template. Finding that kind of change needs different tools.

**Zero-scale blocks are checked only in files on your disk.** The check needs the whole file, so it does not run on Hugging Face scans. It covers the `Q8_0` and `Q4_K` block types.

**A zero scale is not always a sign of hidden data.** When a block contains only very small weights, rounding can turn its scale into zero while the block still holds data. GGUF Radar currently reports any data in such a block as `MALICIOUS`. If that is the only finding, look closer before you treat the file as harmful. The `sanitize` command clears those bytes either way, and this does not change the model.

**Rebuilding does not repair a harmful template.** The `sanitize` command removes hidden data, but it keeps the chat template unless you replace or remove it.

**A clean result is not a guarantee.** It means that none of the checks found anything. Download models from publishers you trust, and keep scanning them, because files in a repository can change after you first check them.
