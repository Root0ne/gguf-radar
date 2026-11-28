# GGUF Radar documentation

GGUF Radar checks LLM model files for hidden malware and poisoned chat templates without running them. These pages explain how to use it and what its results mean.

1. [Getting started](getting-started.md) shows how to install GGUF Radar and run a first scan.
2. [Scanning files and Hugging Face models](scanning.md) covers every way to choose what to scan.
3. [Building a clean copy](sanitizing.md) explains the `sanitize` command.
4. [Comparing a chat template with the original model](comparing-templates.md) explains the `compare-template` command.
5. [Understanding the results](results.md) explains the verdicts, the findings and the JSON report.
6. [How the checks work](how-it-works.md) describes what GGUF Radar looks for inside a model file.
7. [Using GGUF Radar in CI and in Python](ci-and-python.md) shows how to block unsafe models automatically.
8. [Limitations](limitations.md) lists what GGUF Radar cannot see.
