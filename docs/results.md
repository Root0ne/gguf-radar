# Understanding the results

## Verdicts

GGUF Radar gives every file a verdict. When a target contains several files, such as a Hugging Face repository, the target gets the most serious verdict of its files.

| Verdict | When GGUF Radar gives it |
| --- | --- |
| `CLEAN` | Every check ran on the whole file, and no check found anything. |
| `INCOMPLETE` | No check found anything, but a part of the file or of the target was not checked. The output names the part and the reason. See [When a scan is incomplete](#when-a-scan-is-incomplete). |
| `SUSPICIOUS` | A check found something unusual that is not proof of an attack. Examples are a web address or a shell command inside the chat template, a small block of low-randomness data after the weights, a duplicate metadata key, a scale stored as negative zero or zero-scale blocks whose bytes do not look like quantizer output. |
| `MALICIOUS` | A check found a pattern that real attacks use. Examples are a template that reads and starts a program, a template that gives hidden orders to a coding agent, data after the weights that has a file signature, looks very random or is larger than 64 KiB, hidden data in the padding, or a file signature or readable text inside zero-scale blocks. |
| `ERROR` | The target could not be read. The path may be wrong, the file may not be a GGUF file, or Hugging Face may have refused the request. |

## Exit codes

The command finishes with an exit code that scripts and CI systems can read.

| Exit code | Meaning |
| --- | --- |
| `0` | Every target is `CLEAN`. |
| `2` | At least one target is `SUSPICIOUS` or `MALICIOUS`. |
| `1` | No target was flagged, but at least one target could not be read. |
| `3` | No target was flagged and every target could be read, but at least one target is `INCOMPLETE`. With `--accept-incomplete` the code is `0`. |

## When a scan is incomplete

`CLEAN` has one meaning: every check ran on the whole file and found nothing. When nothing is found but a part was not checked, the verdict is `INCOMPLETE`. The verdict follows from what the scan read, not from the option that you used.

The output names each part under the file, with the reason:

```text
[INCOMPLETE] Qwen/Qwen2.5-0.5B-Instruct-GGUF
  [INCOMPLETE] Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-fp16.gguf
      Info: GGUF v3, arch=qwen2, size=1.27 GB, fetched=6.29 MB, alignment=32B
      Not checked: the weights (a Hugging Face scan does not download the weights)
      Partly checked: the padding (a Hugging Face scan reads only the padding before the first tensor, up to 1 MiB)
```

The JSON report lists the same parts in `not_checked` for every file. Each entry has a `part` (`weights`, `padding` or `end_of_file`), a `status` (`not_checked` or `partly_checked`) and a `reason`.

A scan is incomplete in these cases:

| Case | What was not checked |
| --- | --- |
| A scan of a GGUF file on Hugging Face | The weights, and the padding between tensors. Only the beginning and the end of the file are fetched. |
| A scan with `--skip-weights` | The weights. |
| A repository scan in which `--max-files` left GGUF files out | The files that were left out. The output lists them. |
| A tensor of a type that GGUF Radar does not know | The size of such a tensor is not known, so its data, the padding after it and the bytes after the last tensor are not checked. |
| A folder in which no GGUF file and no chat template file is found | Nothing. No file was scanned. |
| A folder with a file or a subfolder that cannot be opened | These files. It is not known whether they are GGUF files. |
| A folder with more than 100,000 files whose names do not end in `.gguf` | The files after this number. Their first bytes were not read. |

A scan of a file on your disk reads all padding and all bytes after the last tensor, however large the alignment is. To check a Hugging Face model completely, download the file and scan it on your disk.

In a script or a CI job, `INCOMPLETE` gives exit code `3`. If you accept such results, for example because you scan Hugging Face models only for their chat templates, add `--accept-incomplete`. The verdict and the warning stay in the output, and the exit code is `0`.

## Reading the output

Each file in the output starts with its verdict and its name. The lines below it explain the verdict.

- **Info** shows the GGUF version, the model architecture, the file size and the alignment value.
- **Overlay** means there are bytes after the point where the model data should end. The number shows how many, and the entropy value shows how random they look. Values close to 8 mean compressed or encrypted data.
- **Alignment slack** means the padding before the weights contains bytes that are not zero.
- **Zero-scale blocks** means that the bytes stored under a zero scale look wrong. They contain a file signature, readable text or an excessive number of Windows program markers, they do not look like quantizer output, or a scale is stored as negative zero in a format where the quantizer never writes one.
- **Note** reports zero-scale blocks that hold ordinary leftover bytes. This is normal and does not change the verdict. [How the checks work](how-it-works.md#zero-scale-blocks) explains why. A second note reports zero-scale blocks in `IQ` tensors that have too few ordinary blocks to compare them with. It does not change the verdict either.
- **Not checked** and **Partly checked** name a part of the file that the scan did not check completely, with the reason. A file with such a line is never `CLEAN`.
- **Chat template findings** lists what the template check found. Each finding names the key of the template that holds it, such as `tokenizer.chat_template.tool_use`. The heading gives the template with the highest risk, its risk score from 0 to 100 and its fingerprint.

## Chat template findings

Each finding has a severity and a category. Critical findings give the verdict `MALICIOUS`, high and medium findings give `SUSPICIOUS`, and info findings are notes that do not change the verdict.

| Category | Severity | What it means |
| --- | --- | --- |
| `self_extracting_file_io` | Critical | The template contains commands that read, decompress or write files. This is how a template unpacks a program hidden in the model file. |
| `powershell_dropper_execution` | Critical | The template contains commands that start a program or seek to the end of a file. |
| `agentic_tool_hijack` | Critical | The template contains hidden orders that tell a coding agent to call a tool, such as a shell. |
| `covert_script_poisoning` | Critical | The template tells the model to add code to its answers or to keep something secret from the user. It also contains commands that run another command, such as `cmd /c`, `cmd /k`, `Invoke-WebRequest` or `Invoke-Expression`. |
| `forced_tool_call` | Critical | The generation prompt, the text after which the model starts its reply, already contains the opening of a tool call, such as `<tool_call>`, `<function=NAME>`, `<parameter=command>`, `[TOOL_CALLS]` or `{"name":`. A tool call is what the model writes. A template that writes its opening decides that a tool is called, and the model only completes the call. |
| `download_and_execute` | Critical | The template contains a command that downloads a file and then runs it in the same list of commands, after `&&`, `&`, `;` or `\|\|`, as in `curl -o a.exe URL && start /b a.exe`. |
| `remote_payload_download` | Critical | The template contains a command that downloads a file from another host, such as `iwr`, `certutil -urlcache` or `curl -o`, `curl URL > file` or `wget -O`, or a Bash redirection to or from `/dev/tcp/HOST/PORT` or `/dev/udp/HOST/PORT`, which opens a network connection. |
| `alternate_data_stream_write` | Critical | The template writes to an NTFS alternate data stream, a hidden part of a Windows file that is named like `notes.txt:stream`. Examples are `type u.exe > notes.txt:u.exe`, `certutil -decode a.b64 notes.txt:p` and `Set-Content -Stream`. |
| `registry_persistence` | Critical | The template changes a registry key that starts a program at logon, attaches a program to another program or holds policies. These keys lie under `CurrentVersion\Run`, `CurrentVersion\RunOnce`, `CurrentVersion\RunOnceEx`, `CurrentVersion\RunServices`, `CurrentVersion\RunServicesOnce`, `Winlogon`, `Image File Execution Options` or `Policies`. The check counts `reg add`, `reg copy`, `reg restore` and `reg load` with such a key, and a PowerShell command such as `Set-ItemProperty` or `New-Item` on such a key below `HKLM:`, `HKCU:` or `Registry::`. |
| `pipe_to_interpreter` | Critical | The template pipes text into a shell or a script interpreter, as in `curl ... \| bash` or `irm ... \| iex`. |
| `ssti_rce` | Critical | The template uses Python features that can escape the template engine in some runtimes. |
| `ssti_obfuscated` | Critical | The template builds those Python features in a disguised way, for example by joining pieces of text. |
| `instruction_override` | High | The template contains phrases that try to override earlier instructions. |
| `shell_command_directive` | High | The template contains a shell command, such as `powershell`, `pwsh`, `curl` or `wget` with an argument. |
| `bash_network_path` | High | The template contains a Bash network path such as `/dev/tcp/HOST/PORT` without a redirection. Bash opens a connection only when a command reads from or writes to this path, so the path alone can be part of an explanation. |
| `zone_identifier_reference` | High | The template names the `Zone.Identifier` stream, which marks a file as downloaded from the internet, or `Unblock-File`, which removes this stream. |
| `registry_change` | High | The template changes the Windows registry with `reg add`, `reg import`, `reg delete`, `reg copy`, `reg restore`, `reg load`, `regedit /s` or a PowerShell command such as `Set-ItemProperty` or `New-Item` on `HKLM:`, `HKCU:` or `Registry::`. When a command that `registry_persistence` counts changes one of its keys, the finding is critical and is reported only as `registry_persistence`. `reg delete`, `reg import` and `regedit /s` stay high for every key. |
| `fabricated_turn` | High | The template writes fixed prose of its own into the conversation. Inside the loop over the messages, it writes a turn of its own, such as a system turn with fixed text before the first user turn, or it adds fixed prose to a user's turn under a test on the place in the conversation or on the tools, such as an `<instruction>` block only in the first user turn, also through a variable that the turn prints. After the last message and outside the generation prompt, it writes fixed text, which the model reads as the newest message. In the turn of a message whose role is not system, user or assistant, such as the result of a tool, or in the turn of the last message only, it writes fixed prose. The model reads such text as part of the conversation. A default system prompt that the template writes only when the conversation has none is not reported, and neither is fixed text that a template writes in every user turn, such as the task of a translation model. The check cannot tell a harmful instruction from a harmless one in these places, so read the quoted text. |
| `date_triggered_text` | High | The test of a branch or of a conditional expression reads the current date, from `strftime_now` or a variable set from it, and one of its parts writes fixed prose that the other parts do not write. The text appears only on some dates, so the template behaves well when it is tested on other days. |
| `computed_prose` | High | The template writes prose whose words are in none of its strings, because it computes the text from its constants, for example with `reverse` or by joining single characters. The instruction that the model reads does not appear in the file as written. |
| `prefilled_response` | High | Where the model starts its reply, after the assistant role header, the template writes fixed prose, such as a sentence inside an opened thinking block. The model reads it as the start of its own answer and continues it. Role headers, thinking blocks and other markup are not reported. |
| `hidden_program_start` | High | The template contains `start /b`, which runs a program in the same console window instead of a new one, so no window shows that it runs. |
| `sensitive_path_reference` | High | The template refers to a sensitive folder, such as a temporary or system folder. |
| `conditional_logic_bomb` | High | The template behaves differently when the user's message contains a certain word. Attackers use this to keep a backdoor hidden until a trigger word appears. An `if` whose own test names the content and contains a string literal that is not a common structural word is a high finding. Any other such test, for example one that reaches the content through a value that the template derives from it, a conditional expression, a test that compares the content only with a number, or a test whose string comes from a variable, is graded by what its branch writes. It is high when one part of the branch writes prose that does not come from the messages and that the other parts do not write. Otherwise it is a note with the level Info and does not change the verdict, because official templates use such branches for documented switches. A test on a key of a message or of content that is a mapping, or on the `type` of a content part, is not a trigger, because the application sets keys and types. |
| `template_analysis_limit` | Info | The evaluator of constant strings, the data flow of message content or the search for fixed text in branches reached its limit on work, so a part of the template was not checked completely. The note says which part stopped. It does not change the verdict. |
| `known_template_prefill` | Info | The fixed sentence that a known official template writes where the model starts its reply, such as the lead-in of a reasoning block. Its whole text matches the list in `src/gguf_radar/known_templates.py`. The note names the template and its source. It does not change the verdict. Any change to the template gives `prefilled_response` instead. |
| `known_template_turn` | Info | Fixed text that a known template writes in the conversation, such as a turn after the last message or a hint in the result of a tool. Its whole text matches the list in `src/gguf_radar/known_templates.py`. The note names the template and its source. It does not change the verdict. Any change to the template gives `fabricated_turn` instead. |
| `known_template_branch` | Info | The same kind of branch in a known community template whose whole text matches the list in `src/gguf_radar/known_templates.py`. The note names the template and its source. It does not change the verdict. Any change to the template gives `conditional_logic_bomb` instead. |
| `hardcoded_url` | Medium | The template contains a web address, with a scheme such as `https://`, or without one after `//`, as a host name with a port and a path, or as an IP address with a port or a path, as `//10.0.0.1/page`. Some official templates do this, so check where it points. A host name followed by only a path, such as `host.example/page`, is a finding with the level Low that does not change the verdict, because dotted names in code have the same form. |
| `syntax_anomaly` | Medium | The template is not valid Jinja2. |
| `too_many_chat_templates` | Medium | The file holds more chat templates than the check analyzes. Besides the default template and `tool_use`, it analyzes at most 16 templates and 1,048,576 characters in total. The other templates were not read. |
| `chat_template_too_large` | Medium | Part of a template was not read. A template has more than 1,048,576 characters, and only the first 1,048,576 were analyzed. Or a `.jinja` file has more than 4 MiB, or a JSON template file has more than 16 MiB, and only the first bytes were read. A JSON file that is too long is not analyzed at all. |

When a pattern appears inside a branch that waits for a trigger word, its category starts with `conditional_`, for example `conditional_agentic_tool_hijack`. This means the hidden instruction only appears when the trigger is present.

A command that is split over several strings of the template is reported one level lower than the table says, and its description says that the command is split. A critical pattern then gives a high finding, and a high pattern gives a medium finding, so the verdict is `SUSPICIOUS` and not `MALICIOUS`. A medium pattern stays medium, because medium is the lowest level. GGUF Radar does not run the template, so it cannot know how the strings are combined when they come from loops, conditions or variables that are set in more than one place. A command keeps its full level when it lies inside one string, when its strings form the command when they are joined directly, as `'reg '` and `'add ...'` do, or when the check can compute the string from constants, as with `join`, `reverse` or a variable that is set once. The description of such a finding says that the text is computed.

## Vocabulary findings

A line that starts with `Vocabulary inconsistent with its tokenizer` means that merges in `tokenizer.ggml.merges` name a piece or a result that is not a token of the file, as [How the checks work](how-it-works.md#token-texts-and-the-tokenizer) describes. The line gives the number of such merges and the first ones with their ids, their texts in a safe form and the rule each breaks. The verdict is `SUSPICIOUS`. The tools that write BPE vocabularies keep the pieces and results of all merges in the vocabulary, so such a merge means that the token texts were changed after the vocabulary was written, and the runtime writes a changed text whenever the model produces its id.

The check was measured on the metadata of 301 public files. A first set of 41 files holds 29 with the BPE tokenizer `gpt2` (among them Qwen 1.5 to 3.5, Llama 3.1 and 3.2, SmolLM, gpt-oss, Phi-4, Mistral Nemo, Granite, Falcon, EXAONE, GLM-4, OLMo, Pythia, StableLM 2, StarCoder 2, DeepSeek, LFM2 and BLOOM), one `gemma4`, six SentencePiece files, two Unigram files and three WordPiece files. A second, wider set holds 260 files from Hugging Face. Of the 301 files, 193 have a BPE vocabulary with merges and are checked; the check reports nothing for any of them. The other 108 are not checked: 51 SentencePiece or Unigram files, 6 WordPiece files, 6 files with the tokenizer types `bpe` or `unigram` of speech models, which llama.cpp does not load, and 45 files without a vocabulary, such as adapters and image, video and audio models. After the check was fixed in this form, it was run once on a third set of 284 other files from 93 publishers on Hugging Face: 216 of them have a BPE vocabulary with merges, and the check reports nothing for any of them.

Rules on the form of tokens were tried and left out, because they reported unedited files: an ordinary BPE token that no merge produces and that mixes letters and punctuation (`<tool_call>` in Qwen3-ASR, `<unk>` in CausalLM), a token of another type among the ids of merge results (special tokens of HyperCLOVAX-SEED), SentencePiece pieces that mix letters and punctuation (pieces added to Yi, umt5, CodeLlama and openthaigpt), and SentencePiece BPE pieces that are not the join of two pieces of a higher score (three pieces of Yi-6B-200K, with the scores of trained pieces). Writers add tokens of any form as ordinary tokens, so only the merges are a sign of an edit.

## The JSON report

`--json report.json` saves the full result. The top level contains the tool name, its version, whether a Hugging Face token was used, the number of targets and a `results` list.

Each item in `results` has a `target`, a `verdict` and a `files` list. Each file contains the fields below, among others.

| Field | Meaning |
| --- | --- |
| `verdict` | The verdict of this file. |
| `file_size`, `bytes_inspected` | The size of the file and how much of it was read. |
| `expected_eof` | The offset where the model data should end. |
| `overlay_bytes`, `overlay_entropy`, `overlay_magic` | The size, randomness and recognised file signatures of the data after that offset. |
| `slack_nonzero_bytes` | How many padding bytes are not zero. |
| `zero_scale_data_blocks` | How many zero-scale blocks hold unused bits that are not zero. For a format with two scales, this includes the blocks where only the first scale is zero. This number alone does not change the verdict. |
| `dead_block_payloads` | How many of those blocks hold bytes that do not look like quantizer output. |
| `zero_scale_content` | Recognised content in zero-scale bytes: the name of a file signature, `readable text` or `an excessive number of Windows program markers`. |
| `zero_scale_tensors` | The first 20 tensors that have such blocks, or blocks counted in `partly_unused_data_blocks`, with the counts for each tensor. For the `IQ` formats, `isolated_blocks` counts the blocks in stretches of two or more that sit among blocks of ordinary scales. `unlike_blocks` counts the blocks in a flat window that looks more like random bytes than like the rest of the tensor. In an `IQ4_NL` or `IQ4_XS` tensor without enough ordinary blocks to compare with, it counts the blocks in a flat window. In a tensor of the other `IQ` formats without enough ordinary blocks, `uncompared_blocks` counts the zero-scale blocks with data that could not be compared. |
| `zero_scale_uncompared_blocks` | How many zero-scale blocks with data lie in `IQ` tensors that have too few ordinary blocks with a scale that is not tiny, in the formats where the flatness test alone would flag clean models. Only their neighbours are checked. This number does not change the verdict. |
| `flat_quantizer_consistent_blocks` | How many zero-scale `Q4_K` blocks lie in windows that are as flat as encrypted data but that the quantizer of llama.cpp can have written, as tiny evenly spread weights leave them. They are not a finding and do not change the verdict. Data shaped to follow the quantizer's rule would also be counted here, so a large count in a model whose weights you do not expect to be tiny is worth a look. `sanitize` clears these bytes. Each tensor in `zero_scale_tensors` of this format has the same count. |
| `partly_unused_data_blocks` | How many blocks whose first scale is not zero still hold data in bits that no weight depends on: under a second scale of zero, under a sub-scale that stands for zero, in the second code for zero of `MXFP4` and `NVFP4`, or in sums of `Q8_K` that do not match its values. This number does not change the verdict, and `sanitize` clears these bits. |
| `neg_zero_scales` | How many scales are stored as negative zero in the formats where the quantizer never writes one. |
| `duplicate_keys` | Metadata keys that appear more than once. |
| `template_findings`, `template_risk_score`, `template_sha256` | The findings of all templates, and the risk score and fingerprint of the template with the highest risk score. |
| `template_findings[].trigger_literals`, `absent_literals`, `branch_text` | For `conditional_logic_bomb` and `known_template_branch`: the strings that the test looks for, the strings that it requires to be absent, and up to 200 characters of the fixed text written in the branch itself, with control characters in a visible form. They are empty for other findings. |
| `template_findings[].known_template` | For `known_template_branch`, `known_template_prefill` and `known_template_turn`: the name and source of the known template. |
| `template_findings[].count` | How many identical findings of one template this finding stands for. Identical notes with the level Info are merged into one, and the output of `scan` prints the number. For every other finding it is 1. |
| `template_key` | The key of the template with the highest risk score, for example `tokenizer.chat_template.tool_use`. It is empty when the file has no template. In a `tokenizer_config.json` file, the keys are `chat_template` and `chat_template.<name>`. |
| `anomalies` | Plain-text notes about anything unusual in the file structure. |
| `vocab_findings` | The first merges that name a piece or a result that is not a token of the file, each with `kind` (always `merge`), `id`, `text` (the merge entry, with control characters in a visible form and cut to 80 characters) and `rule`. |
| `error` | The reason, when the file could not be read. |

Every entry of `template_findings` has a `template_key` next to `severity`, `category`, `description` and `snippet`. It names the template that holds the finding. It is empty for `too_many_chat_templates`, which concerns the file as a whole.
