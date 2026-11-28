# Limitations

GGUF Radar checks the structure of a model file and the text of its chat template. It never runs either of them. This keeps your machine safe, but it also means that some problems are out of its reach.

**The template check looks for known patterns.** A template written carefully to avoid those patterns can pass, and a harmless template can sometimes match one. Treat a `SUSPICIOUS` verdict as a reason to read the template, not as proof of an attack.

**GGUF Radar does not check what the model has learned.** A model can be trained to give harmful answers without any change to its file structure or its template. Finding that kind of change needs different tools.

**Zero-scale blocks are checked only in files on your disk.** The check needs the whole file, so it does not run on Hugging Face scans. It reads every tensor of the `Q8_0`, `Q4_0`, `Q5_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K` and `Q6_K` types.

**Some quantization formats are not inspected.** These are the `IQ` formats, `Q4_1`, `Q5_1`, `Q8_1`, `Q8_K`, the ternary and 1-bit formats and the floating-point formats of 4 and 8 bits. Data hidden in them is not found, and `sanitize` does not clear it. The `IQ` formats are left out because the bytes behind a zero scale there form indexes into lookup tables, and GGUF Radar has not checked against the quantizer which of them are unused and what the quantizer leaves there. A wrong rule would clear bytes that the model uses or flag clean models, so it is better to leave them out.

**Some unused bytes are not covered.** In a `Q2_K`, `Q4_K` or `Q5_K` block with a zero `d` and a non-zero `dmin`, the scale bytes that belong to `d` are unused as well, but they are mixed with the bytes that belong to `dmin`, so they are neither checked nor cleared. The same holds for the minimums of a block whose `dmin` is zero and whose `d` is not.

**Hidden data that imitates weights is not detected.** Bytes under a zero scale are normal in many clean models, so GGUF Radar flags them only when they contain a file signature or readable text, when they are as flat as encrypted data, or when the `Q8_0` quantizer cannot have written them. Data that is shaped to follow the distribution of real weights looks like ordinary leftover bytes, and so does encrypted data that is smaller than 4096 bytes. The flatness test is not used for `Q5_K` and `Q5_0`, so encrypted data in those two types is found only when it contains a file signature or readable text. Encrypted data that is shaped to follow the `Q8_0` rule can stay just below the flatness limit in some windows. The `sanitize` command clears every one of these bytes, whatever they contain, and this does not change the model.

**A negative zero is a finding in two formats only.** The `Q8_0` and `Q4_K` quantizers never write a scale of negative zero, so GGUF Radar reports one. The quantizers of `Q4_0`, `Q5_0`, `Q3_K` and `Q6_K` write it themselves, for example for a block of weights that are all zero. In those formats, and in `Q2_K` and `Q5_K`, a negative zero counts as an ordinary zero scale and is left as it is.

**Evenly spread small weights can look like encrypted data.** If a model has a region of very small weights that are spread evenly between a lowest and a highest value, the bytes left under its zero scales are flat, and GGUF Radar reports them as `SUSPICIOUS` in every format where the flatness test is used. In a test model with nine kinds of small weights, two evenly spread regions were reported in `Q4_K` and one in `Q8_0`. In `Q3_K` and `Q6_K` the same regions came close to the limit without crossing it. Small weights that follow a bell shape, that are mostly zero or that all have the same sign are not affected. If this is the only finding in a model that you built yourself, the file is fine.

**Rebuilding does not repair a harmful template.** The `sanitize` command removes hidden data, but it keeps the chat template unless you replace or remove it.

**A clean result is not a guarantee.** It means that none of the checks found anything. Download models from publishers you trust, and keep scanning them, because files in a repository can change after you first check them.
