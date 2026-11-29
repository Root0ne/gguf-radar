# Security Policy

## Reporting a vulnerability

Please do not report vulnerabilities in GGUF Radar as public issues. Use GitHub's private reporting instead: open the **Security** tab of this repository and choose **Report a vulnerability**, or go to <https://github.com/Root0ne/gguf-radar/security/advisories/new>.

Include the output of `gguf-radar --version`, the steps to reproduce the problem and what an attacker could gain. You will get a first reply within a week. Fixes are released as soon as they are ready, and reporters are credited in the advisory unless they ask otherwise.

## What counts as a vulnerability

- A crafted file or server response that makes GGUF Radar execute code, read or write files outside its target, or hang or exhaust memory.
- A way to make `sanitize` keep hidden data while reporting the file as clean, or change the model weights.
- A file built to be reported as `CLEAN` while it carries one of the payload types GGUF Radar claims to detect.

A model that evades the pattern-based template checks is usually a detection gap rather than a vulnerability. Please report it with the "False positive or false negative" issue template, unless the bypass is generic and you prefer to disclose it privately first.

## Supported versions

Only the latest release receives security fixes.

## Samples

Never attach live malware to an issue, pull request or advisory. Share a SHA-256 hash and, if the file is public, a link to it.
