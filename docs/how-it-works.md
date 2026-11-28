# How the checks work

## The parts of a GGUF file

A GGUF file has four parts in a fixed order:

1. A header and a metadata table. The metadata includes the chat template.
2. A table that lists every block of weights, called a tensor, with its size and position.
3. Padding that moves the start of the weights to a round offset.
4. The weights themselves.

Model runtimes such as llama.cpp read the header, find each tensor at the position the table gives, and read exactly that many bytes. Anything outside those ranges is never read. This is what makes hiding data possible, and it is also what makes it detectable, because GGUF Radar can calculate exactly which bytes should be there.

## The chat template

The chat template is a small Jinja2 program. Before every reply, the runtime passes the conversation through it to build the text the model reads. A poisoned template can add instructions that the user never sees. It can tell the model to start every answer with a command for the user to run, or it can tell a coding agent to download and run a script when the user types a certain word.

GGUF Radar never runs the template. It parses the template into a syntax tree, which shows its structure without executing it, and looks for patterns that attacks use. These include file and process commands, hidden orders to agents, conditions that wait for a trigger word, and Python features that can escape the template engine. [Understanding the results](results.md) lists every pattern.

Safetensors and PyTorch models keep the same kind of template in a separate file, so GGUF Radar checks those files too.

## Data after the last tensor

The tensor table tells GGUF Radar where the last tensor ends. The file should end there. When it does not, the extra bytes are reported together with how random they look and whether they start with a known file signature, such as a Windows program or a ZIP archive.

On Hugging Face, GGUF Radar reads only the beginning and the end of the file to do this, so it does not need to download the weights.

This kind of hiding works only in GGUF files. The Safetensors loader rejects a file that has extra bytes, so it is not a concern for Safetensors models.

## Padding

The padding before the weights should contain only zeros. Some files use a large alignment value, which makes the padding large. That is allowed, so GGUF Radar does not reject large values. It reports the padding only when it contains bytes that are not zero.

## Zero-scale blocks

Quantized weights are stored in small blocks. Each block has a scale, and every value in the block is multiplied by that scale when the model loads. If the scale is zero, the values in the block never affect the model, so they can be used to hide data.

A zero scale with data behind it is also a normal result of quantization. The quantizer calculates the scale with 32-bit precision, writes the values, and then stores the scale with 16-bit precision. When all the weights in a block are very small, roughly below 0.000004, the stored scale rounds to zero while the values are already written. Models with pruned, untrained or very small weights contain many such blocks, and they are harmless.

GGUF Radar therefore does not treat these bytes as a finding. It counts them, shows the count as a note, and looks for four signs that something else wrote them:

- **The quantizer cannot have written the block.** In the `Q8_0` format, the quantizer always maps the largest value of a block to 127 or -127, and it never writes -128. A zero-scale block that breaks this rule gives the verdict `SUSPICIOUS`.
- **The bytes are as flat as encrypted data.** Values written by the quantizer follow the bell shape of the weights, so some values are much more common than others. Encrypted and compressed data uses every value equally often. GGUF Radar measures this in windows of 4096 bytes, and a flat window gives the verdict `SUSPICIOUS`.
- **The bytes are recognisable content.** If the zero-scale bytes contain a known file signature, such as a program or a ZIP archive, or if several of them form readable text, the verdict is `MALICIOUS`.
- **A scale is stored as negative zero.** The quantizer never writes negative zero, so the verdict is `SUSPICIOUS`.

These checks cover the `Q8_0` and `Q4_K` block types. They need the whole file, so they run only on files on your disk.

## Rebuilding a clean copy

The `sanitize` command uses the same knowledge in reverse. It writes a new file that contains only the parts a runtime reads, in a standard layout, and clears the unused bytes in zero-scale blocks. [Building a clean copy](sanitizing.md) explains the details.
