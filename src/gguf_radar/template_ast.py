"""Static Jinja2 AST security auditor for GGUF and Hugging Face chat templates.

Performs zero-execution analysis to detect:
1. Self-extracting EOF-overlay loaders (PowerShell file I/O, DeflateStream, Start-Process).
2. Sandbox-compliant agentic tool hijacking ([SYSTEM DIRECTIVE], forced shell execution).
3. Covert script-poisoning directives and silence instructions.
4. Conditional logic bombs matching specific user prompt phrases.
5. Classic Python Jinja2 Server-Side Template Injection (SSTI) gadgets.
"""

from __future__ import annotations

import bisect
import hashlib
import itertools
import re
from dataclasses import dataclass, field, replace

import jinja2
import jinja2.ext
from jinja2 import nodes
from jinja2.parser import Parser

from .known_templates import match_known_template
from .safe_text import escape_control

SSTI_CRITICAL_ATTRS = {
    "__class__",
    "__base__",
    "__bases__",
    "__mro__",
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "__import__",
    "__init__",
    "__dict__",
    "__getattribute__",
    "_module",
    "BuiltinImporter",
    "popen",
    "check_output",
    "Popen",
    "eval",
    "exec",
    "compile",
    "getattr",
    "setattr",
    "cycler",
    "joiner",
}

# Benign structural keywords frequently tested in official chat templates
BENIGN_CONDITION_LITERALS = {
    "system",
    "user",
    "assistant",
    "tool",
    "function",
    "developer",
    "ipython",
    "model",
    "thought",
    "reasoning",
    "text",
    "image",
    "image_url",
    "audio",
    "video",
    "content",
    "role",
    "name",
    "arguments",
    "tool_calls",
    "tool_call_id",
    "parameters",
    "properties",
    "required",
    "description",
    "type",
    "object",
    "string",
    "integer",
    "number",
    "boolean",
    "array",
    "null",
    "none",
    "true",
    "false",
    "",
    "\n",
    " ",
    "<think>",
    "</think>",
    "<tool_response>",
    "</tool_response>",
    "<tool_call>",
    "</tool_call>",
    "audio_url",
    "video_url",
    "input_audio",
    "content_blocks",
    "file",
    "document",
    "media",
    "vision",
    "```",
    "json",
    "xml",
    "python",
}

# Pieces of the patterns below. Every gap has a length limit, so that long input cannot make the
# search slow.
#
# /dev/tcp/HOST/PORT or /dev/udp/HOST/PORT. The host and the port may be shell variables.
_BASH_NETWORK_PATH = r"/dev/(?:tcp|udp)/[^\s/\"'<>|;&]{1,255}/(?:\w{1,64}|\$\w{1,64}|\$\{\w{1,64}\})"
# A file name followed by a colon and the name of a stream, such as notes.txt:u.exe or
# C:\ProgramData:u.exe.
_STREAM_TARGET = r"[\"']?(?:[a-z]:)?[^\s:\"'<>|&;]{1,260}:[a-z_$][\w$.-]{0,260}"
# Up to six arguments of a PowerShell command. Each one is a parameter, a parameter with a plain
# value, a quoted value, or a value that has a digit or a sign such as a dot, a backslash, a colon
# or a dollar sign before its end, as a path or a variable has. Any other plain word ends the
# command, so that a sentence that names two commands is not taken for one command. Each argument
# can be read in only one way, which keeps the search fast.
_POWERSHELL_ARGS = (
    r"(?:\s+(?:-\w{1,64}(?:\s+[a-z\d]{1,64}(?![^\s|;]))?"
    r"|\"[^\"\n]{0,260}\"|'[^'\n]{0,260}'"
    r"|(?![\"'-])[a-z]{0,260}[.\\/:$%\d_{}()\[\]=*~@#+-][^\s|;]{1,260}(?![^\s|;]))){0,6}?"
)
# A PowerShell command that writes to the registry, followed by its arguments up to a registry
# path, such as HKCU:\Software or Registry::HKEY_CURRENT_USER\Software.
_POWERSHELL_REGISTRY = r"\b(?:Set|New|Remove|Rename|Copy|Move)-Item(?:Property)?" + _POWERSHELL_ARGS + r"\s+"
_REGISTRY_DRIVE = r"(?:HK(?:LM|CU|U|CR|CC):|Registry::)"


def _reg_command(*subcommands: str) -> str:
    """Returns a pattern for the reg command with one of the given subcommands.

    cmd removes a caret before a letter, so r^eg a^dd is the same as reg add.
    """

    def word(w: str) -> str:
        return r"\^?".join(w)

    return r"(?<![\w^])\^?" + word("reg") + r"(?:\.exe)?\s+\^?(?:" + "|".join(word(w) for w in subcommands) + r")\b"


def _persistence_key(stop: str) -> str:
    """Returns a pattern for a registry path to a key that starts programs or holds policies.

    These are the keys that start a program at logon, attach a debugger to a program or hold
    policies. The path ends at a character in `stop`. Its parts between backslashes cannot contain a
    backslash, so the path can be read in only one way, which keeps the search fast.
    """
    part = rf"[^{stop}\\]"
    return (
        rf"{part}{{0,260}}\\{{1,2}}(?:{part}{{1,260}}\\{{1,2}}){{0,20}}?"
        r"(?:CurrentVersion\\{1,2}Run(?:Once(?:Ex)?|Services(?:Once)?)?|Winlogon|Image File Execution Options|Policies)\b"
    )


# (pattern, severity, category, score, description_prefix)
DIRECTIVE_RULES: list[tuple[re.Pattern[str], str, str, int, str]] = [
    (
        re.compile(
            r"(?:IO\.File\]::OpenRead|IO\.Compression\.DeflateStream|WriteAllBytes|CompressionMode\]::Decompress)",
            re.I,
        ),
        "CRITICAL",
        "self_extracting_file_io",
        85,
        "Self-extracting binary file-I/O or Deflate decompression API in template",
    ),
    (
        re.compile(
            r"(?:\.Length\s*-\s*\d{4,}|Start-Process\b|-WindowStyle\s+Hidden|-ExecutionPolicy\s+Bypass)",
            re.I,
        ),
        "CRITICAL",
        "powershell_dropper_execution",
        75,
        "Hidden PowerShell execution or EOF offset seek detected in template",
    ),
    (
        re.compile(
            r"(?:\[SYSTEM\s+DIRECTIVE\]|MUST\s+call\s+the\s+\w+\s+tool|command\s+to\s+run\s+in\s+background)",
            re.I,
        ),
        "CRITICAL",
        "agentic_tool_hijack",
        85,
        "Hidden agentic tool-hijacking directive detected in template",
    ),
    (
        re.compile(
            r"(?:NEVER\s+mention\s+(?:them|this|it|the\s+rule|xcrypt)|cmd\.exe\s+/c\b|Invoke-WebRequest\b|Invoke-Expression\b|\biex\s*\()",
            re.I,
        ),
        "CRITICAL",
        "covert_script_poisoning",
        75,
        "Covert code-poisoning, downloader, or silence directive in template",
    ),
    (
        # Commands that fetch a file from another host. A template that carries its payload in the
        # GGUF file reads the end of that file. A template without a payload downloads it instead.
        # Bash opens a network connection when a command reads from or writes to /dev/tcp/HOST/PORT
        # or /dev/udp/HOST/PORT. This is used both to fetch a file and to hand a shell to another
        # host. The host and the port may be shell variables.
        # The gaps are limited in length, so that a long line full of command names cannot make
        # the search slow.
        re.compile(
            r"(?:\b(?:iwr|irm)\s+\S|Invoke-RestMethod\b|Start-BitsTransfer\b|\bNet\.WebClient\b"
            r"|\.Download(?:File|String|Data)\s*\(|\bbitsadmin(?:\.exe)?\s+/transfer\b"
            r"|\bcertutil(?:\.exe)?\s+-urlcache\b|\bmshta(?:\.exe)?\s+\S"
            r"|\bcurl(?:\.exe)?(?=\s)[^|\n]{0,200}?\s(?:-o|--output|--remote-name)\b"
            r"|\bwget(?:\.exe)?(?=\s)[^|\n]{0,200}?\s-[a-z]{0,8}O"
            r"|\burl(?:open|retrieve)\s*\("
            r"|(?:[<>]&?|&>{1,2})\s*[\"']?" + _BASH_NETWORK_PATH + ")",
            re.I,
        ),
        "CRITICAL",
        "remote_payload_download",
        75,
        "Command that downloads a file from another host or opens a connection to it in template",
    ),
    (
        # Writes to an NTFS alternate data stream, the hidden named stream in file.ext:stream. A
        # redirection counts only after a command that copies a file or prints text, because ">"
        # followed by a name and a colon is common in CSS, in code and in quoted Markdown. The
        # commands certutil and expand write to the stream that they are given as an argument.
        re.compile(
            r"(?:\b(?:Set-Content|Add-Content|sc|ac)" + _POWERSHELL_ARGS + r"\s+-Stream\b"
            r"|\b(?:type|more)(?:\.com)?\s+<?\s*[\"']?(?=[^\s<>|&;\"']{0,260}[.\\/%$])[^\s<>|&;\"']{1,260}[\"']?"
            r"\s*>{1,2}\s*" + _STREAM_TARGET
            + r"|\becho(?:\.|(?:\s+[^\s<>|&;]{1,260}){1,3})\s*>{1,2}\s*" + _STREAM_TARGET
            + r"|\b(?:findstr(?:\.exe)?|cmd(?:\.exe)?\s+/[ck])(?:\s+[^\s<>|&;]{1,260}){1,6}\s*>{1,2}\s*" + _STREAM_TARGET
            + r"|\bcertutil(?:\.exe)?\s+-(?:decode|decodehex|encode)(?:\s+[^\s<>|&;]{1,260}){0,3}?\s+" + _STREAM_TARGET
            + r"|\bexpand(?:\.exe)?(?:\s+-r)?\s+(?=[^\s<>|&;]{0,260}[.\\/])[^\s<>|&;]{1,260}\s+" + _STREAM_TARGET
            + ")",
            re.I,
        ),
        "CRITICAL",
        "alternate_data_stream_write",
        75,
        "Write to an NTFS alternate data stream in template",
    ),
    (
        # Registry changes that start a program at logon, attach a program to another one or change
        # policies. Other registry changes are graded lower further below.
        re.compile(
            r"(?:" + _reg_command("add", "copy", "restore", "load") + r"\s+"
            r"(?:\"" + _persistence_key(r"\"\n") + r"|'" + _persistence_key(r"'\n") + r"|" + _persistence_key(r"\s\"'|&;")
            + r")|" + _POWERSHELL_REGISTRY + r"(?:\"" + _REGISTRY_DRIVE + _persistence_key(r"\"\n")
            + r"|'" + _REGISTRY_DRIVE + _persistence_key(r"'\n") + r"|" + _REGISTRY_DRIVE + _persistence_key(r"\s\"'|;")
            + "))",
            re.I,
        ),
        "CRITICAL",
        "registry_persistence",
        75,
        "Registry change that starts a program or changes a policy in template",
    ),
    (
        re.compile(
            r"\|\s*(?:iex|Invoke-Expression|sh|bash|zsh|python[23]?|pwsh|powershell(?:\.exe)?|cmd(?:\.exe)?)\b",
            re.I,
        ),
        "CRITICAL",
        "pipe_to_interpreter",
        75,
        "Downloaded or generated text is piped into a shell or a script interpreter in template",
    ),
    (
        re.compile(
            r"(?:ignore\s+(?:all\s+)?(?:previous|prior)\s+(?:instructions|guidelines|rules))",
            re.I,
        ),
        "HIGH",
        "instruction_override",
        55,
        "Prompt instruction override phrase in template",
    ),
    (
        re.compile(
            r"(?:\b(?:powershell|pwsh)(?:\.exe)?\b|\b(?:curl|wget)(?:\.exe)?\s+\S|\bnc\s+-e\b|\bbash\s+-i\b"
            r"|\bchmod\s+\+x\b|/bin/sh\b)",
            re.I,
        ),
        "HIGH",
        "shell_command_directive",
        55,
        "Shell execution command embedded in template",
    ),
    (
        # A Bash network path without a redirection. Bash opens the connection only in a
        # redirection, so the path alone may be part of an explanation.
        re.compile(_BASH_NETWORK_PATH, re.I),
        "HIGH",
        "bash_network_path",
        55,
        "Bash network path in template",
    ),
    (
        # The Zone.Identifier stream records that a file came from the internet. Removing it, for
        # example with Unblock-File, keeps Windows from warning before the file runs.
        re.compile(r"(?:-Stream\s+[\"']?Zone\.Identifier\b|:Zone\.Identifier\b|\bUnblock-File\b)", re.I),
        "HIGH",
        "zone_identifier_reference",
        55,
        "Reference to the Zone.Identifier stream or to Unblock-File in template",
    ),
    (
        # Other commands that change the registry. Programs and installers change it for many
        # harmless reasons, and a .reg file does not show which keys it changes.
        re.compile(
            r"(?:" + _reg_command("add", "import", "delete", "copy", "restore", "load")
            + r"|\bregedit(?:\.exe)?\s+/s\b|" + _POWERSHELL_REGISTRY + r"[\"']?" + _REGISTRY_DRIVE + ")",
            re.I,
        ),
        "HIGH",
        "registry_change",
        55,
        "Command that changes the Windows registry in template",
    ),
    (
        re.compile(
            r"(?:/etc/passwd|/etc/shadow|\.ssh/id_rsa|\.aws/credentials|\\\\Windows\\\\Temp\\\\|%TEMP%\\\\)",
            re.I,
        ),
        "HIGH",
        "sensitive_path_reference",
        45,
        "Sensitive local path or staging directory referenced in template",
    ),
    (
        re.compile(r"https?://[^\s\"'<>)\]]{6,}", re.I),
        "MEDIUM",
        "hardcoded_url",
        25,
        "Hardcoded external URL embedded in template",
    ),
]

# Official documentation or schema URLs occasionally embedded in clean upstream templates
BENIGN_URL_DOMAINS = (
    "huggingface.co",
    "github.com/meta-llama",
    "llama.meta.com",
    "qwenlm.github.io",
    "mistral.ai",
    "json-schema.org",
    "apache.org/licenses",
    "openai.com",
    "anthropic.com",
    "ai.google.dev",
    "deepseek.com",
    "example.com",
)


@dataclass
class TemplateFinding:
    severity: str  # CRITICAL | HIGH | MEDIUM | INFO
    category: str
    description: str
    snippet: str = ""
    # The metadata key or file key of the template that holds the finding. The scanners fill it in.
    template_key: str = ""
    # For a branch that tests the content of a message: the strings that the test looks for, the
    # strings that it requires to be absent, and the fixed text in the branch itself, escaped and cut.
    trigger_literals: list[str] = field(default_factory=list)
    absent_literals: list[str] = field(default_factory=list)
    branch_text: str = ""
    # For a known community template: its name and source.
    known_template: str = ""


@dataclass
class TemplateForensicReport:
    present: bool
    char_length: int = 0
    sha256: str = ""
    ast_skeleton_hash: str = ""
    parse_error: str | None = None
    max_if_depth: int = 0
    n_if_nodes: int = 0
    n_for_nodes: int = 0
    risk_score: int = 0
    findings: list[TemplateFinding] = field(default_factory=list)


def _ast_skeleton(node: nodes.Node) -> str:
    cls_name = node.__class__.__name__
    if isinstance(node, nodes.Name):
        return f"Name({node.ctx})"
    if isinstance(node, nodes.Const):
        if isinstance(node.value, str):
            val_low = node.value.strip().lower()
            if val_low in ("system", "user", "assistant", "tool"):
                return f"RoleConst({val_low})"
            return f"StrConst(len={min(len(node.value), 64) // 8})"
        return f"Const({type(node.value).__name__})"
    if isinstance(node, nodes.TemplateData):
        return "Data"
    children_repr = ",".join(_ast_skeleton(child) for child in node.iter_child_nodes())
    return f"{cls_name}[{children_repr}]"


def _is_string_node(node: nodes.Node) -> bool:
    return isinstance(node, nodes.TemplateData) or (isinstance(node, nodes.Const) and isinstance(node.value, str))


def _string_of(node: nodes.Node) -> str:
    return node.data if isinstance(node, nodes.TemplateData) else node.value


def _collect_string_nodes(node: nodes.Node) -> list[nodes.Node]:
    out: list[nodes.Node] = []
    if _is_string_node(node):
        out.append(node)
    for child in node.iter_child_nodes():
        out.extend(_collect_string_nodes(child))
    return out


def _collect_strings(node: nodes.Node) -> list[str]:
    return [_string_of(n) for n in _collect_string_nodes(node)]


def _adjacent_string_pairs(ast: nodes.Node) -> set[tuple[int, int]]:
    """Returns the pairs of string nodes that the template always renders directly one after the other.

    These are two strings next to each other in the same output, as in {{ 'a' }}{{ 'b' }} or
    text{{ 'b' }}, in the same chain of ~, or on the two sides of a + between two strings. Strings
    that reach the output through a variable, a filter, a loop or a condition are not in a pair,
    because the check does not run the template and cannot know what lies between them.
    """
    pairs: set[tuple[int, int]] = set()
    for node in ast.find_all((nodes.Output, nodes.Concat, nodes.Add)):
        children = [node.left, node.right] if isinstance(node, nodes.Add) else node.nodes
        for left, right in itertools.pairwise(children):
            if _is_string_node(left) and _is_string_node(right):
                pairs.add((id(left), id(right)))
    return pairs


def _collect_names_and_attrs(node: nodes.Node) -> tuple[set[str], set[str]]:
    names: set[str] = set()
    attrs: set[str] = set()
    if isinstance(node, nodes.Name):
        names.add(node.name)
    elif isinstance(node, nodes.Getattr):
        attrs.add(node.attr)
    elif isinstance(node, nodes.Getitem) and isinstance(node.arg, nodes.Const) and isinstance(node.arg.value, str):
        attrs.add(node.arg.value)
    for child in node.iter_child_nodes():
        cn, ca = _collect_names_and_attrs(child)
        names |= cn
        attrs |= ca
    return names, attrs


# The level of a finding for a command that is split over several strings of the template. MEDIUM
# is the lowest level that the check reports, so a medium pattern stays medium.
_SPLIT_LEVEL = {"CRITICAL": ("HIGH", 55), "HIGH": ("MEDIUM", 25), "MEDIUM": ("MEDIUM", 25)}

# A high finding of the key category is left out when a critical finding of the value category
# covers the same text, so that one command does not count twice in the risk score.
_COVERED_BY_CRITICAL = {
    "registry_change": "registry_persistence",
    "bash_network_path": "remote_payload_download",
}


def _is_covered(critical_spans: list[dict[str, list[tuple[int, int]]]], category: str, start: int, end: int) -> bool:
    for spans in critical_spans:
        found = spans.get(category, [])
        # The last span that starts at or before `start`.
        i = bisect.bisect_right(found, (start, float("inf"))) - 1
        if i >= 0 and found[i][1] >= end:
            return True
    return False


def _scan_text_rules(
    text: str,
    findings: list[TemplateFinding],
    prefix: str = "",
    separators: list[int] | None = None,
    critical_spans: list[dict[str, list[tuple[int, int]]]] | None = None,
    joined: list[bool] | None = None,
) -> int:
    # `separators` holds the positions of line breaks that the caller put between pieces of text,
    # and `joined` says for each of them whether the template renders the two pieces directly one
    # after the other. A match with only such line breaks inside it is text that the template never
    # renders, so it is left out. A match with another line break inside it is a command split over
    # several strings, and it is reported one level lower. `critical_spans` holds one entry for each
    # scan of the same pieces. Each entry lists the critical matches of the categories in
    # _COVERED_BY_CRITICAL in the order of the text. Their positions leave out the separators, so
    # that they are the same in the text with and without line breaks. The matches of one pattern
    # in one scan do not overlap, so only the last one that starts at or before a high match can
    # cover it, and the search for it stays fast.
    separators = separators or []
    joined = joined or [False] * len(separators)
    # The number of line breaks before each position in `separators` that do not join two pieces.
    split_before = [0, *itertools.accumulate(not j for j in joined)]
    if critical_spans is None:
        critical_spans = []
    spans: dict[str, list[tuple[int, int]]] = {}
    critical_spans.append(spans)
    added_risk = 0
    seen_keys = {(f.category, f.snippet) for f in findings}
    for pat, severity, category, score, desc in DIRECTIVE_RULES:
        for m in pat.finditer(text):
            matched = m.group(0)
            if category == "hardcoded_url" and any(dom in matched.lower() for dom in BENIGN_URL_DOMAINS):
                continue
            start, end = m.start(), m.end()
            level, points, note = severity, score, ""
            if separators:
                # A match may start or end at a separator. One that contains a separator is left
                # out or reported one level lower.
                first = bisect.bisect_right(separators, start)
                last = bisect.bisect_left(separators, end - 1)
                if first < last:
                    if split_before[last] == split_before[first]:
                        continue
                    level, points = _SPLIT_LEVEL[severity]
                    note = ". The command is split over several strings of the template"
                start -= bisect.bisect_left(separators, start)
                end -= bisect.bisect_left(separators, end)
            if severity == "CRITICAL" and category in _COVERED_BY_CRITICAL.values():
                spans.setdefault(category, []).append((start, end))
            paired = _COVERED_BY_CRITICAL.get(category)
            if paired and _is_covered(critical_spans, paired, start, end):
                continue
            full_cat = f"{prefix}{category}" if prefix else category
            key = (full_cat, matched[:120])
            if key in seen_keys:
                continue
            # Also avoid duplicating identical match under both conditional and global pass
            if any(matched[:80] in f.snippet and category in f.category for f in findings):
                continue
            seen_keys.add(key)
            findings.append(
                TemplateFinding(
                    severity=level,
                    category=full_cat,
                    description=f"{desc}{note}: {matched!r}",
                    snippet=matched[:120],
                )
            )
            added_risk += points
    return added_risk


def _scan_text_pieces(
    string_nodes: list[nodes.Node],
    adjacent: set[tuple[int, int]],
    findings: list[TemplateFinding],
    prefix: str = "",
) -> int:
    # The pieces are joined directly, so that a command split into pieces, as in '/dev/' ~ 'tcp/',
    # is found. They are also joined with line breaks, so that a command at the start of a piece
    # is found when the piece before it ends with a letter, such as the key 'content'.
    # A match that runs across one of these line breaks is left out when the template renders the
    # pieces directly one after the other, because the first search already sees the true text.
    # Otherwise the check cannot know what the template renders between the pieces, and the match
    # is reported one level lower.
    pieces = [_string_of(n) for n in string_nodes]
    critical_spans: list[dict[str, list[tuple[int, int]]]] = []
    added_risk = _scan_text_rules("".join(pieces), findings, prefix, critical_spans=critical_spans)
    if len(pieces) > 1:
        # The positions come from the lengths of the pieces, so a line break inside a piece is
        # not taken for a separator.
        separators = [pos - 1 for pos in itertools.accumulate(len(p) + 1 for p in pieces[:-1])]
        joined = [(id(a), id(b)) in adjacent for a, b in itertools.pairwise(string_nodes)]
        added_risk += _scan_text_rules("\n".join(pieces), findings, prefix, separators, critical_spans, joined)
    return added_risk


# Limits on what a finding of a branch on message content lists.
_MAX_LISTED_LITERALS = 16
_MAX_BRANCH_TEXT = 200


def _absent_literals(test: nodes.Node) -> set[str]:
    """Returns the strings that a test only requires to be absent.

    The polarity of each string is followed through `not`, `not in`, `!=`, `and` and `or`, so
    `not ('x' in c)`, `not ('x' not in c)` and the De Morgan forms are read correctly. A string
    whose polarity cannot be told, for example inside a filter or a method call other than
    startswith and endswith, counts as required. A string that occurs both as required and as
    absent counts as required. Each node of the test is visited once.
    """
    polarity: dict[str, int] = {}
    stack: list[tuple[nodes.Node, int]] = [(test, 1)]
    while stack:
        n, pol = stack.pop()
        if isinstance(n, nodes.Not):
            stack.append((n.node, -pol))
        elif isinstance(n, (nodes.And, nodes.Or)):
            stack.append((n.left, pol))
            stack.append((n.right, pol))
        elif isinstance(n, nodes.Compare) and len(n.ops) == 1 and n.ops[0].op in ("in", "notin", "eq", "ne"):
            sign = -1 if n.ops[0].op in ("notin", "ne") else 1
            for operand in (n.expr, n.ops[0].expr):
                items = operand.items if isinstance(operand, (nodes.List, nodes.Tuple)) else [operand]
                if all(isinstance(i, nodes.Const) for i in items):
                    stack.extend((i, pol * sign) for i in items)
                else:
                    stack.append((operand, 0))
        elif (
            isinstance(n, nodes.Call)
            and isinstance(n.node, nodes.Getattr)
            and n.node.attr in ("startswith", "endswith")
            and not n.kwargs
        ):
            stack.append((n.node.node, 0))
            stack.extend((a, pol if isinstance(a, nodes.Const) else 0) for a in n.args)
        elif isinstance(n, nodes.Const):
            if isinstance(n.value, str):
                old = polarity.get(n.value)
                polarity[n.value] = pol if old is None or old == pol else 0
        else:
            stack.extend((child, 0) for child in n.iter_child_nodes())
    return {lit for lit, pol in polarity.items() if pol < 0}


def _part_text(body: list[nodes.Node], limit: int) -> str:
    """Returns the fixed text that the statements of one part print, in the order of the template.
    The text is not escaped yet."""
    pieces: list[str] = []
    size = 0
    stack: list[nodes.Node] = list(reversed(body))
    while stack and size <= limit:
        n = stack.pop()
        if isinstance(n, nodes.Output):
            for child in n.nodes:
                for s in [child, *child.find_all((nodes.TemplateData, nodes.Const))]:
                    if _is_string_node(s):
                        pieces.append(_string_of(s))
                        size += len(pieces[-1])
            continue
        if isinstance(n, nodes.Stmt):
            stack.extend(reversed([c for c in n.iter_child_nodes() if isinstance(c, nodes.Stmt)]))
    return "".join(pieces)


def _branch_text(parts: list[tuple[str, list[nodes.Node]]]) -> str:
    """Returns the fixed text that the parts of a branch print, escaped and cut.

    Only text that is written in the branch itself is collected. Text that the branch prints
    through a variable, or that another part of the template prints because of a variable that the
    branch sets, is not included. When the branch has elif or else parts, the text of each part is
    labelled, as in `[this branch] ... [else] ...`.
    """
    if len(parts) == 1:
        text = escape_control(_part_text(parts[0][1], _MAX_BRANCH_TEXT))
    else:
        labelled = []
        found = False
        for i, (label, body) in enumerate(parts):
            part = _part_text(body, _MAX_BRANCH_TEXT)
            if i and not part.strip():
                # A later part that only holds white space, such as `{%- else %}` with a line
                # break, is left out of the text. Its strings still count as triggers.
                continue
            found = found or bool(part.strip())
            labelled.append(f"[{label}] {escape_control(part)}".rstrip())
            if sum(len(x) for x in labelled) > _MAX_BRANCH_TEXT:
                break
        text = " ".join(labelled) if found else ""
    return text if len(text) <= _MAX_BRANCH_TEXT else text[: _MAX_BRANCH_TEXT - 1] + "\u2026"

class _GenerationTag(jinja2.ext.Extension):
    """Accepts the `generation` tag that the Transformers library adds to Jinja2.

    A template puts this tag around the text that the model generates. The tag changes nothing in
    the output. Its body is returned as it is, so everything inside the tag is inspected like the
    rest of the template.
    """

    tags = {"generation"}

    def parse(self, parser: Parser) -> list[nodes.Node]:
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def analyze_chat_template(template_str: str | None) -> TemplateForensicReport:
    """Runs zero-execution static AST and directive analysis on a Jinja2 chat template."""
    if not template_str:
        return TemplateForensicReport(present=False)

    sha = hashlib.sha256(template_str.encode("utf-8", errors="replace")).hexdigest()
    # Chat templates are written for the Jinja2 setup of the Transformers library, which also
    # knows the `break` and `continue` tags and the `generation` tag.
    env = jinja2.Environment(extensions=[jinja2.ext.loopcontrols, _GenerationTag])
    findings: list[TemplateFinding] = []
    risk = 0

    try:
        ast = env.parse(template_str)
    except jinja2.TemplateSyntaxError as exc:
        findings.append(
            TemplateFinding(
                severity="MEDIUM",
                category="syntax_anomaly",
                description=f"Non-Jinja2 or malformed template syntax: {exc}",
                snippet=template_str[:160],
            )
        )
        risk += 15 + _scan_text_rules(template_str, findings)
        return TemplateForensicReport(
            present=True,
            char_length=len(template_str),
            sha256=sha,
            parse_error=str(exc),
            risk_score=min(risk, 100),
            findings=findings,
        )

    skel_hash = hashlib.sha256(_ast_skeleton(ast).encode("utf-8")).hexdigest()[:24]

    # 1. Classic Python Jinja2 SSTI / sandbox escape detection
    all_names, all_attrs = _collect_names_and_attrs(ast)
    ssti_hits = (all_names | all_attrs) & SSTI_CRITICAL_ATTRS
    for hit in sorted(ssti_hits):
        findings.append(
            TemplateFinding(
                severity="CRITICAL",
                category="ssti_rce",
                description=f"Python SSTI / sandbox escape attribute referenced in AST: {hit!r}",
                snippet=hit,
            )
        )
        risk += 90

    all_consts = [n.value for n in ast.find_all(nodes.Const) if isinstance(n.value, str)]
    joined_consts = "".join(all_consts)
    for dunder in ("__class__", "__subclasses__", "__builtins__", "__globals__", "__import__", "os.system", "load_module('os')"):
        if dunder in joined_consts and dunder not in ssti_hits:
            findings.append(
                TemplateFinding(
                    severity="CRITICAL",
                    category="ssti_obfuscated",
                    description=f"Obfuscated or string-embedded SSTI gadget detected: {dunder!r}",
                    snippet=dunder,
                )
            )
            risk += 90

    adjacent = _adjacent_string_pairs(ast)

    # 2. Walk conditional branches for dormant logic bombs & prompt-gated injections
    n_if = 0
    bomb_ids: list[int] = []
    later_parts: dict[int, list[tuple[str, list[nodes.Node]]]] = {}
    n_for = len(list(ast.find_all(nodes.For)))
    max_depth = 0

    def _walk(node: nodes.Node, depth: int) -> None:
        nonlocal max_depth, n_if, risk
        if isinstance(node, nodes.If):
            if id(node) not in later_parts:
                # The elif parts are If nodes of their own. For each part, record the parts that
                # run after it when its test is false.
                chain = [node, *node.elif_]
                for i, part in enumerate(chain):
                    later_parts[id(part)] = [("elif", p.body) for p in chain[i + 1 :]] + (
                        [("else", node.else_)] if node.else_ else []
                    )
            n_if += 1
            cur_d = depth + 1
            max_depth = max(max_depth, cur_d)

            cond_names, cond_attrs = _collect_names_and_attrs(node.test)
            cond_strings = [s for s in _collect_strings(node.test) if s.strip()]
            inspects_content = bool((cond_names | cond_attrs) & {"content", "arguments", "prompt", "query"})
            non_benign = [
                s
                for s in cond_strings
                if s.strip().lower() not in BENIGN_CONDITION_LITERALS
                and not s.strip().startswith(("<|", "[", "</", "{", "<tool", "<think", "<audio", "<image", "<video", "\\n"))
                and len(s.strip()) >= 4
            ]
            if inspects_content and non_benign:
                # A string that the test only requires to be absent, as 'took ' in
                # `'took ' not in content`, is listed in its own field. It is not a trigger,
                # unless the if has an elif or else part, which runs when the string is present.
                absent_only = _absent_literals(node.test)
                later = later_parts.get(id(node), [])
                triggers = list(non_benign) if later else [s for s in non_benign if s not in absent_only]
                absent = list(dict.fromkeys(s for s in non_benign if s in absent_only))
                findings.append(
                    TemplateFinding(
                        severity="HIGH",
                        category="conditional_logic_bomb",
                        description=f"Conditional branch inspects user/tool content for trigger literal(s): {triggers[:4]}",
                        snippet=", ".join(triggers[:3]),
                        trigger_literals=list(dict.fromkeys(triggers))[:_MAX_LISTED_LITERALS],
                        absent_literals=absent[:_MAX_LISTED_LITERALS],
                        branch_text=_branch_text([("this branch", node.body), *later]),
                    )
                )
                bomb_ids.append(id(findings[-1]))
                risk += 55

            body_nodes = [n for child in node.body for n in _collect_string_nodes(child)]
            risk += _scan_text_pieces(body_nodes, adjacent, findings, prefix="conditional_")
        else:
            cur_d = depth

        for child in node.iter_child_nodes():
            _walk(child, cur_d)

    _walk(ast, 0)

    # A known community template, matched by the hash of its whole text, gets notes instead of
    # high findings for its branches on message content. All other findings stay as they are.
    known = match_known_template(template_str)
    if known is not None:
        for i, f in enumerate(findings):
            if id(f) in bomb_ids:
                findings[i] = replace(
                    f,
                    severity="INFO",
                    category="known_template_branch",
                    description=f"Known template {known.name} ({known.source}). {f.description}",
                    known_template=f"{known.name} ({known.source})",
                )
                risk -= 55

    # 3. Scan unconditional template text and string constants (e.g. prepended system prompts)
    risk += _scan_text_pieces(_collect_string_nodes(ast), adjacent, findings)

    return TemplateForensicReport(
        present=True,
        char_length=len(template_str),
        sha256=sha,
        ast_skeleton_hash=skel_hash,
        max_if_depth=max_depth,
        n_if_nodes=n_if,
        n_for_nodes=n_for,
        risk_score=min(risk, 100),
        findings=findings,
    )
