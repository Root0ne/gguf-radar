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

Some formats store a second scale next to the first, which is used to shift the values. The first scale is called `d` and the second one `dmin`. If `d` is zero and `dmin` is not, the values of the block are still unused, but the stored scales and minimums still change the weights. GGUF Radar treats the values of such a block like any other unused bytes and leaves its scales alone.

A zero scale with data behind it is also a normal result of quantization. The quantizer calculates the scale with 32-bit precision, writes the values, and then stores the scale with 16-bit precision. When all the weights in a block are very small, roughly below 0.000004, the stored scale rounds to zero while the values are already written. Models with pruned, untrained or very small weights contain many such blocks, and they are harmless. In the formats with two scales, most of these blocks keep a non-zero `dmin`, because the second scale is larger than the first.

GGUF Radar therefore does not treat these bytes as a finding. It counts them, shows the count as a note, and looks for four signs that something else wrote them:

- **The quantizer cannot have written the block.** In the `Q8_0` format, the quantizer always maps the largest value of a block to 127 or -127, and it never writes -128. A zero-scale block that breaks this rule gives the verdict `SUSPICIOUS`. GGUF Radar uses no rule like this for the other formats, because none was found that holds for every quantizer setting and for every real file. For example, the largest 6-bit sub-scale of a `Q4_K` block is 63 in files that were quantized without an importance matrix, but 5 to 6.6 percent of the blocks in a file that was quantized with one do not follow this.
- **The bytes are as flat as encrypted data.** Values written by the quantizer follow the bell shape of the weights, so some values are much more common than others. Encrypted and compressed data uses every value equally often. GGUF Radar measures this in windows of 4096 bytes, and a flat window gives the verdict `SUSPICIOUS`. The test is only used for the formats in the table below where real quantizer output was measured to be clearly apart from random bytes.
- **The bytes are recognisable content.** If the zero-scale bytes contain a known file signature, such as a program or a ZIP archive, or if they form readable text, the verdict is `MALICIOUS`.
- **A scale is stored as negative zero.** The `Q8_0` and `Q4_K` quantizers never write negative zero, so the verdict is `SUSPICIOUS`. The other quantizers take the scale from a signed value and write negative zero themselves when all weights of a block are very small, so a negative zero is not a finding there. It counts as a zero scale.

Readable text needs extra care, because leftover bytes often look like letters. In a test with the real quantizer, small weights that all had the same sign left bytes such as `wgvf` in up to 72 percent of the blocks of a `Q4_0` tensor. GGUF Radar therefore reports text only when all of the following are true:

- The printable bytes fill at least 128 bytes in consecutive blocks.
- No more than a quarter of the bytes in a block repeat the byte before them. Weights that are mostly zero leave long rows of one byte behind, such as `PPPPPPPP`.
- They use at least 16 different characters.
- At least 8 percent of them are spaces, tabs or line breaks, and these are at least three times as common as the byte values next to them. Leftover values are spread smoothly, so a leftover byte that equals a space comes with about as many bytes that are one lower or one higher.
- In every format except `Q8_0`, the bytes stop being printable when the two halves of each byte are swapped. The two halves of a byte hold bits of different weights there, and the quantizer treats these weights alike. Leftover bytes are therefore printable about as often after the swap as before it. Text is not.

A `Q8_0` block that the quantizer cannot have written is not a leftover. It counts as text when it is filled with printable bytes.

A Windows program starts with the letters `MZ` and stores the position of its header a little further on. GGUF Radar follows every `MZ` to that position. If a tensor holds millions of `MZ` markers that point to positions further on in the file, GGUF Radar cannot follow them all, and it reports an excessive number of Windows program markers. Leftover bytes hold about one `MZ` in 65536 bytes, so only a file that was built to hide a program among decoys reaches this number.

These are the formats that GGUF Radar inspects, with the bytes that are unused when the scale is zero.

| Format | Block | Unused when every scale is zero | Unused when only `d` is zero | Flatness test |
| --- | --- | --- | --- | --- |
| `Q8_0` | 32 weights, 34 bytes | The 32 values. | Not applicable. | Yes |
| `Q4_0` | 32 weights, 18 bytes | The 16 bytes of 4-bit values. | Not applicable. | Yes |
| `Q5_0` | 32 weights, 22 bytes | The 4 bytes of high bits and the 16 bytes of 4-bit values. | Not applicable. | No |
| `Q2_K` | 256 weights, 84 bytes | The 16 bytes of scales and the 64 bytes of 2-bit values. | The 64 bytes of values. | Yes |
| `Q3_K` | 256 weights, 110 bytes | Everything except the scale `d`: 32 bytes of high bits, 64 bytes of values and 12 bytes of scales. | Not applicable. | Yes, on the high bits |
| `Q4_K` | 256 weights, 144 bytes | The 12 bytes of scales and the 128 bytes of 4-bit values. | The 128 bytes of values. | Yes |
| `Q5_K` | 256 weights, 176 bytes | The 12 bytes of scales, the 32 bytes of high bits and the 128 bytes of values. | The 32 bytes of high bits and the 128 bytes of values. | No |
| `Q6_K` | 256 weights, 210 bytes | Everything except the scale `d`: 128 bytes of low bits, 64 bytes of high bits and 16 bytes of scales. | Not applicable. | Yes, on the high bits |

The flatness test is off for `Q5_K` and `Q5_0`, because the low four bits of a 5-bit value are spread almost evenly even in real quantizer output. In measurements, windows of real quantizer output fell as low as 0.0035 for `Q5_0` and 0.0068 for `Q5_K` on the flatness scale. That is below the limit of 0.01 and in the range that random bytes reach, so the two could not be told apart. Hidden data in these two formats is still found when it contains a file signature or readable text.

All the layouts follow the block definitions and the dequantization functions of llama.cpp. The `IQ` formats, `Q4_1`, `Q5_1`, `Q8_1`, `Q8_K` and the other formats that are not in the table are not inspected. [Limitations](limitations.md) explains why.

These checks read every tensor of the formats in the table, so a scan takes about as long as reading the file once. They read the file in pieces of 64 MiB, so a large tensor does not have to fit into memory, and the result does not depend on the size of the pieces. They need the whole file, so they run only on files on your disk.

## Rebuilding a clean copy

The `sanitize` command uses the same knowledge in reverse. It writes a new file that contains only the parts a runtime reads, in a standard layout, and clears the unused bytes in zero-scale blocks. [Building a clean copy](sanitizing.md) explains the details.
