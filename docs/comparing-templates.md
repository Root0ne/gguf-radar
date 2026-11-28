# Comparing a chat template with the original model

The template check in `scan` looks for known attack patterns. A template that was written to avoid those patterns passes it, and so does a template that changes the model only in some situations, for example when tools are part of the prompt. The `compare-template` command does not depend on patterns. It compares the chat template in a GGUF file with the template of the model that the file was converted from.

A converter copies the chat template without changes. When the two texts differ, someone changed the template after the original publisher wrote it, and that deserves a look. The command never runs a template.

## Using the command

Compare a file on your disk with the original model on Hugging Face:

```bash
gguf-radar compare-template ./model.gguf --base Qwen/Qwen2.5-0.5B-Instruct
```

Compare a file or a whole repository on Hugging Face. The target can have the same forms as in `scan`, and `--base` can pin a revision in the same way, with `tree/` and a branch name, a tag or a commit hash:

```bash
gguf-radar compare-template owner/model-GGUF --base https://huggingface.co/owner/model/tree/9217f5db
```

If a repository has several GGUF files, the command reads the header of each file and compares each distinct template once. It names the files that carry the template. It checks up to 20 files, and `--max-files` changes this number.

## The base

`--base` takes one of two things:

- A Hugging Face repository of the original model. GGUF Radar reads the template the way the Transformers library does. It uses `chat_template.jinja` if the repository has one. If not, it uses `chat_template.json`, and then the `chat_template` entry of `tokenizer_config.json`, which can be a single text or a list of named templates.
- A local file that holds the template text.

Without `--base`, the command looks for the original model in the metadata of the GGUF file. It tries these keys in this order:

1. `general.source.huggingface.repository`, `general.source.url` and `general.source.repo_url` name the repository that the file was converted from. Only a few converters write them.
2. `general.base_model.0.repo_url` names the parent of the model. For an instruction-tuned model this is often the pretrained model that it was trained from, and not the model that was converted. Its template can differ without any harm, so the command says so. It does not use this key when `general.base_model.count` is more than one.

The command does not build an address from `general.base_model.0.organization` and `general.base_model.0.name`. The name is written in a form such as `Qwen2.5 0.5B`, which is not the name of the repository. It also ignores `general.repo_url`, which in some files names the publisher.

If the file names no repository, the command stops and asks for `--base`. In every case it prints which base it used and why.

## What counts as equal

The templates are equal when their text is the same. Two differences are ignored because they have no effect on the output of the template and because they come from reading and writing files. These are the line ending style, so that `\r\n` and `\r` count as `\n`, and one newline at the end of the text. The result then says that the templates are identical after this normalization. Every other difference counts, including spaces, tabs, empty lines and a second newline at the end.

A GGUF file can hold a named template next to the default one, for example `tokenizer.chat_template.tool_use`. The command compares the templates with the same name. A template that exists on only one side is a difference.

## Reading the result

The first line of the output is `IDENTICAL` or `DIFFERENT`. When a file could not be compared, the line says `ERROR`.

For `DIFFERENT`, the command prints a unified diff of the two templates. Then it prints the findings of the template check for the base and for the target, and it says which findings appear only in the target. If the template check finds nothing in the target, the difference still needs a manual look. Most differences are harmless, as the next section explains. A finding that appears only in the target is the strongest reason to distrust the file.

Add `--json` and a file name to save the same information as JSON. Use `--json -` to print only the JSON.

| Exit code | Meaning |
| --- | --- |
| `0` | Every template is `IDENTICAL`. |
| `2` | At least one template is `DIFFERENT`. |
| `1` | The comparison could not be made, for example because the base is missing or gated. |

## Why a template can differ without harm

- Publishers such as Unsloth edit templates on purpose, for example to fix a bug or to add support for tools.
- The original publisher changed the template after the file was converted. The command compares with the current revision of the base, so an old GGUF file can differ from a newer template. Pin the revision with `tree/` to compare with the revision that was current at the time of the conversion.
- Files in one repository can come from different sources, so that two files hold two templates.
- The metadata names the parent model and not the model that was converted.

## What the command cannot do

- If the original repository is itself malicious, the comparison says nothing, because both templates are the same.
- If the metadata names a false base, the comparison says nothing. Check the base yourself, or give it with `--base`.
- It cannot tell a harmless change from a harmful one. It shows the difference, and a person has to read it.
- It compares only chat templates. It does not look at the weights or at the other parts of the file, which `scan` checks.
- It does not read the files in `additional_chat_templates` of a base repository.
