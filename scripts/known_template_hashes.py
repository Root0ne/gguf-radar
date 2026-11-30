"""Downloads the known templates at their recorded revisions and checks their hashes.

Usage:
    python scripts/known_template_hashes.py            # check every entry, exit 1 on a mismatch
    python scripts/known_template_hashes.py --print    # print the hash of each downloaded file

For a tokenizer_config.json file, the hash is that of its chat_template string. Every other file is
hashed as it is. The files are read anonymously and are not saved.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from gguf_radar.known_templates import KNOWN_TEMPLATES  # noqa: E402

MAX_BYTES = 16 * 1024 * 1024


def raw_url(source: str, revision: str, path: str) -> str:
    if source.startswith("https://github.com/"):
        repo = source.removeprefix("https://github.com/")
        return f"https://raw.githubusercontent.com/{repo}/{revision}/{path}"
    return f"{source}/resolve/{revision}/{path}"


def template_text(path: str, data: bytes) -> str:
    text = data.decode("utf-8")
    if Path(path).name == "tokenizer_config.json":
        template = json.loads(text)["chat_template"]
        if not isinstance(template, str):
            raise ValueError(f"{path}: chat_template is not a single string")
        return template
    return text


def main() -> int:
    show = "--print" in sys.argv[1:]
    failed = 0
    for entry in KNOWN_TEMPLATES:
        for path in entry.paths:
            url = raw_url(entry.source, entry.revision, path)
            req = urllib.request.Request(url, headers={"User-Agent": "gguf-radar-known-templates"})
            with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310
                data = resp.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ValueError(f"{url} is larger than {MAX_BYTES} bytes")
            digest = hashlib.sha256(template_text(path, data).encode("utf-8")).hexdigest()
            ok = digest == entry.sha256
            failed += not ok
            if show or not ok:
                print(f"{'ok' if ok else 'MISMATCH'} {digest} {url}")
    print(f"{failed} mismatch(es)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
