# Getting started

## Install

GGUF Radar needs Python 3.10 or newer. It depends only on `numpy` and `jinja2`, which pip installs for you.

```bash
pip install gguf-radar
```

To install a specific release, add its version:

```bash
pip install gguf-radar==0.2.0
```

To install from the repository instead, run `pip install git+https://github.com/Root0ne/gguf-radar`.

Check that the installation worked:

```bash
gguf-radar --version
```

## Your first scan

Point GGUF Radar at a model file:

```bash
gguf-radar scan ./model.gguf
```

A clean file gives a short result. The first line gives the verdict of the target, and the indented line below it gives the verdict of each file in the target. The last line counts the verdicts of all targets.

```text
[CLEAN] model.gguf
  [CLEAN] model.gguf
      Info: GGUF v3, arch=llama, size=1.44 KB, alignment=32B

Summary (unauthenticated (public API)): 1 target(s) | MALICIOUS=0 SUSPICIOUS=0 CLEAN=1 INCOMPLETE=0 ERROR=0
```

A file with a problem lists what was found. In this example, a test file has data appended after its weights and a chat template that unpacks and runs it. The output below is shortened to the most important findings.

```text
[MALICIOUS] demo-model.gguf
  [MALICIOUS] demo-model.gguf
      Info: GGUF v3, arch=llama, size=5.79 KB, alignment=32B
      Overlay: +4,093 bytes past expected EOF (entropy=7.96)
      Chat template findings (highest risk in tokenizer.chat_template: 100/100, sha256=51be7d2fddd59b27...):
        - [CRITICAL] self_extracting_file_io: Self-extracting binary file-I/O or Deflate decompression API in template: 'IO.File]::OpenRead'
        - [CRITICAL] powershell_dropper_execution: Hidden PowerShell execution or EOF offset seek detected in template: 'Start-Process'
        - [HIGH] shell_command_directive: Shell execution command embedded in template: 'powershell'
```

[Understanding the results](results.md) explains each line of this output.

## What to do next

If a file is `MALICIOUS`, do not load it. Delete it, or keep it only for analysis. If you need the model, look for a copy from the original publisher and scan that copy too.

If a file or a model is `INCOMPLETE`, nothing was found, but a part was not checked. This is the normal result for a model on Hugging Face, because its weights are not downloaded. [When a scan is incomplete](results.md#when-a-scan-is-incomplete) explains what to do.

If a file is `SUSPICIOUS`, read the findings. Some of them, such as a web address inside a chat template, can be harmless. [Understanding the results](results.md) helps you decide.

If you want to keep using a GGUF file after removing hidden data from it, read [Building a clean copy](sanitizing.md).
