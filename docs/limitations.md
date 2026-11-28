# Limitations

GGUF Radar checks the structure of a model file and the text of its chat template. It never runs either of them. This keeps your machine safe, but it also means that some problems are out of its reach.

**The template check looks for known patterns.** A template written carefully to avoid those patterns can pass, and a harmless template can sometimes match one. Treat a `SUSPICIOUS` verdict as a reason to read the template, not as proof of an attack.

**GGUF Radar does not check what the model has learned.** A model can be trained to give harmful answers without any change to its file structure or its template. Finding that kind of change needs different tools.

**Zero-scale blocks are checked only in files on your disk.** The check needs the whole file, so it does not run on Hugging Face scans. It covers the `Q8_0` and `Q4_K` block types and the first 128 tensors of those types.

**Hidden data that imitates weights is not detected.** Bytes under a zero scale are normal in many clean models, so GGUF Radar flags them only when they contain a file signature or readable text, when they are as flat as encrypted data, or when the `Q8_0` quantizer cannot have written them. Data that is shaped to follow the distribution of real weights looks like ordinary leftover bytes, and so does encrypted data that is smaller than 4096 bytes. The `sanitize` command clears every one of these bytes, whatever they contain, and this does not change the model.

**Evenly spread small weights can look like encrypted data.** If a model has a region of very small weights that are spread evenly between a lowest and a highest value, the bytes left under its zero scales are flat, and GGUF Radar reports them as `SUSPICIOUS`. Small weights that follow a bell shape, that are mostly zero or that all have the same sign are not affected. If this is the only finding in a model that you built yourself, the file is fine.

**Rebuilding does not repair a harmful template.** The `sanitize` command removes hidden data, but it keeps the chat template unless you replace or remove it.

**A clean result is not a guarantee.** It means that none of the checks found anything. Download models from publishers you trust, and keep scanning them, because files in a repository can change after you first check them.
