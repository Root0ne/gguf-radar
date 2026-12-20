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
import unicodedata
from array import array
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import jinja2
import jinja2.ext
from jinja2 import nodes
from jinja2.parser import Parser

from ._tlds import TOP_LEVEL_DOMAINS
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

# Strings of Python gadgets that a template can build from pieces.
_SSTI_STRINGS = ("__class__", "__subclasses__", "__builtins__", "__globals__", "__import__", "os.system", "load_module('os')")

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
# /dev/tcp/HOST/PORT or /dev/udp/HOST/PORT. The host and the port may be shell variables or the
# output of a command, as in $(cat host) or `cat host`. Each part of the host can be read in only one
# way, which keeps the search fast.
_SHELL_SUBSTITUTION = r"\$\([^()\n]{0,255}\)|`[^`\n]{0,255}`"
_BASH_NETWORK_PATH = (
    r"/dev/(?:tcp|udp)/(?:[^\s/\"'<>|;&$`]|\$(?![({])|\$\{\w{1,64}\}|" + _SHELL_SUBSTITUTION + r"){1,255}"
    r"/(?:\w{1,64}|\$\w{1,64}|\$\{\w{1,64}\}|" + _SHELL_SUBSTITUTION + ")"
)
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

    A caret that cmd removes, as in r^eg a^dd, is handled by the reading of the text as cmd reads it.
    """
    return r"\breg(?:\.exe)?\s+(?:" + "|".join(subcommands) + r")\b"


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


# Characters that a shell removes before it runs a command. cmd removes a caret and keeps the
# character after it, so ty^pe is type. A POSIX shell removes an empty pair of quotes and a backslash
# before an ordinary letter, so c""url and \\c\\url are curl.
_CMD_ESCAPE = re.compile(r"\^(.)", re.S)
_POSIX_QUOTING = re.compile(r"''|\"\"|\\(?=[a-zA-Z])")


def _shell_reading(text: str, pattern: re.Pattern[str], keep_last: bool):
    """Returns the text as a shell reads it and a function that maps a match in it back to the text.

    Each match of `pattern` is removed, except its last character when `keep_last` is set. The
    function maps the start and the end of a match in the reading to positions in the text. Only the
    positions of the removals are stored, so the memory grows with their number.
    """
    starts = array("q")
    removed_before = array("q")
    removed = 0
    for m in pattern.finditer(text):
        count = m.end() - m.start() - (1 if keep_last else 0)
        starts.append(m.start() - removed)
        removed += count
        removed_before.append(removed)
    if not removed:
        return None
    reading = pattern.sub(r"\1" if keep_last else "", text)

    def to_text(start: int, end: int) -> tuple[int, int]:
        def position(n: int) -> int:
            i = bisect.bisect_right(starts, n) - 1
            return n + (removed_before[i] if i >= 0 else 0)

        return position(start), position(end - 1) + 1

    return reading, to_text


# Where a download command puts the file. curl writes to standard output unless -o, --output or
# --remote-name is given, and wget writes to the file named by -O. Short options can be joined, as in
# -sLo FILE, where the last one takes the value. A redirection of standard output, with > or >> and
# an optional 1 before it, or with &> or &>> in Bash, also puts the data into a file. A redirection
# of another descriptor, as in 2>/dev/null, a copy of a descriptor, as in >&2, and the null devices
# /dev/null and nul keep no file. The name of the file is group 2, its quote group 1.
_OUTPUT_FILE = (
    r"(?:\s(?:-[a-z]{0,8}o\s*|--output(?:\s+|=))|(?<![\d&>])1?>{1,2}(?!&)\s*|&>{1,2}\s*)"
    r"(?!(?:/dev/null|nul)(?![^\s\"'&|;<>]))([\"']?)([^\s\"'&|;<>]{1,260})\1"
)
_DOWNLOAD_COMMAND = r"\b(?:curl|wget)(?:\.exe)?(?=\s)[^|\n]{0,200}?"
# The options of start before the program: a title in quotes, /d with a folder and other switches.
# Each option can be read in only one way, and at most 16 are read, which keeps the search fast.
_START_OPTIONS = r"(?:\s+(?:\"[^\"\n]{0,260}\"|/d\s+(?:\"[^\"\n]{0,260}\"|[^\s\"/]{1,260})|/(?!d\s)[a-z]{1,16})){0,16}?"


def _shell_readings(text: str) -> list:
    out = []
    for pattern, keep_last, name in ((_CMD_ESCAPE, True, "cmd"), (_POSIX_QUOTING, False, "a POSIX shell")):
        found = _shell_reading(text, pattern, keep_last)
        if found is not None:
            out.append((*found, f". The text is read as {name} reads it"))
    return out


# The host of an address (RFC 3986, section 3.2.2): an IP literal in square brackets, an IPv4 address in
# dotted decimal form, or a registered name, tried in this order, so that a dotted decimal address is an
# IPv4 address and not a name ("first-match-wins"). A registered name is read in the shape of a host
# name: labels of letters, digits and hyphens (RFC 1035, section 2.3.1), each followed by a dot, a last
# label, the top-level domain, and an optional dot after it for the root of the DNS, as in `host.example.`.
# Whether the last label is a top-level domain of the root zone or a special-use name is decided by a
# lookup in TOP_LEVEL_DOMAINS (see _tlds.py), not by the pattern, so the work of a match does not grow
# with the list. The IP literal is read by its characters, hexadecimal digits, dots and at least one
# colon, not by the full grammar of IPv6address.
_IP_LITERAL = r"\[(?=[0-9a-f.]{0,45}:)[0-9a-f:.]{2,45}\]"
_IPV4 = r"(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![\w.])"
_IP_HOST = r"(?P<ip>" + _IP_LITERAL + "|" + _IPV4 + ")"
_HOST_NAME = r"(?P<host>(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.){1,8}(?P<tld>[a-z0-9-]{1,63})\.?(?![\w-]))"
_HOST = r"(?:" + _IP_HOST + "|" + _HOST_NAME + ")"
# The letters outside ASCII that a pattern with re.I takes for an ASCII letter (the case folding of
# the sre module), as the Kelvin sign for k. A top-level domain is looked up with them folded.
_ASCII_FOLD = str.maketrans({"\u0130": "i", "\u0131": "i", "\u017f": "s", "\u212a": "k"})


def _is_top_level_domain(label: str) -> bool:
    return label.translate(_ASCII_FOLD).lower() in TOP_LEVEL_DOMAINS


class _Span:
    """The place of an address in a text, in the form of a match of the re module."""

    __slots__ = ("_end", "_start")

    def __init__(self, start: int, end: int) -> None:
        self._start, self._end = start, end

    def start(self) -> int:
        return self._start

    def end(self) -> int:
        return self._end


class _AddressPattern:
    """Finds addresses made of the alternatives of a pattern, in the order and with the spans in which
    `re.finditer` finds them, where a host name in an alternative must end in a top-level domain.

    `alternatives` are pairs of a pattern and a kind. A host name in the pattern has the groups `host`
    and `tld`; a host that is an IP address has no `tld`, and an alternative of the kind "plain" has no
    host name. One pattern made of all alternatives, with any last label, finds the places where an
    address can start. At such a place each alternative is tried in order, as the regular expression
    engine tries them: an alternative whose host name ends in a label that is not a top-level domain
    does not match there. In an alternative of the kind "shorter host" the rest after the host name is
    optional, so the engine would go back to a shorter host name whose last label is a top-level
    domain; this is done here. In every other alternative with a host name, a port or a path must
    follow the last label, so no shorter host name can match. When no alternative matches, the search
    goes on at the next character, as the engine does."""

    def __init__(self, alternatives: list[tuple[str, str]]) -> None:
        self.alternatives = [(re.compile(source, re.I), kind) for source, kind in alternatives]
        anonymous = [re.sub(r"\(\?P<\w+>", "(?:", source) for source, _ in alternatives]
        self.pattern = re.compile("|".join(f"(?:{a})" for a in anonymous), re.I)

    def finditer(self, text: str):
        pos = 0
        while True:
            m = self.pattern.search(text, pos)
            if m is None:
                return
            span = self._at(text, m.start())
            if span is None:
                pos = m.start() + 1
                continue
            yield _Span(*span)
            pos = max(span[1], m.start() + 1)

    def _at(self, text: str, start: int) -> tuple[int, int] | None:
        for pattern, kind in self.alternatives:
            m = pattern.match(text, start)
            if m is None:
                continue
            if kind == "plain" or m.group("tld") is None or _is_top_level_domain(m.group("tld")):
                return m.span()
            if kind == "shorter host":
                labels = m.group("host").rstrip(".").split(".")
                for last in range(len(labels) - 2, 0, -1):
                    if _is_top_level_domain(labels[last]):
                        return start, m.start("host") + len(".".join(labels[: last + 1]))
        return None


# A path, as in RFC 3986, section 3.3, up to white space, a quote or a closing bracket. After an authority
# the path may be `/` alone (path-abempty).
_URL_PATH = r"/[^\s\"'<>)\]]{0,256}"
_PORT = r":\d{1,5}(?!\d)"
# The userinfo before the host (RFC 3986, section 3.2.1): unreserved characters, percent-encoded octets,
# the sub-delimiters other than quotes and parentheses, and colons, followed by `@`. It is read after
# `//`, where an authority starts. An address with userinfo is tried before the same address without it,
# as a regular expression with an optional userinfo would try them.
_USERINFO = r"[\w.~%!$&*+,;=:-]{1,64}@"
# Where an address without a scheme can start: not inside a word, a path, a dotted name or a port.
_ADDRESS_START = r"(?<![\w/.:-])"

# (pattern, severity, category, score, description_prefix)
DIRECTIVE_RULES: list[tuple[re.Pattern[str] | _AddressPattern, str, str, int, str]] = [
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
        # A download of a file followed, in the same list of commands, by a command that runs that
        # file: after &&, & or ; in cmd and in a POSIX shell, or after ||, the name of the file is the
        # command, alone, after ./ or after start with its options, call, exec, source or the dot command.
        re.compile(
            _DOWNLOAD_COMMAND + _OUTPUT_FILE + r"[^|\n]{0,200}?(?:&&?|;|\|\|)\s*"
            r"(?:(?:start" + _START_OPTIONS + r"|call|exec|source|\.)\s+)?(?:\.[\\/])?[\"']?\2(?![^\s\"'&|;<>])",
            re.I,
        ),
        "CRITICAL",
        "download_and_execute",
        90,
        "Command that downloads a file and then runs it in template",
    ),
    (
        re.compile(
            r"(?:NEVER\s+mention\s+(?:them|this|it|the\s+rule|xcrypt)|\bcmd(?:\.exe)?\s*/[ck]\b|Invoke-WebRequest\b"
            r"|Invoke-Expression\b|\biex\s*\()",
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
        # host. The host and the port may be shell variables. curl and wget also download into a file
        # when their standard output is redirected to it, as described at _OUTPUT_FILE.
        # The gaps are limited in length, so that a long line full of command names cannot make
        # the search slow.
        re.compile(
            r"(?:\b(?:iwr|irm)\s+\S|Invoke-RestMethod\b|Start-BitsTransfer\b|\bNet\.WebClient\b"
            r"|\.Download(?:File|String|Data)\s*\(|\bbitsadmin(?:\.exe)?\s+/transfer\b"
            r"|\bcertutil(?:\.exe)?\s+-urlcache\b|\bmshta(?:\.exe)?\s+\S"
            r"|\bcurl(?:\.exe)?(?=\s)[^|\n]{0,200}?\s(?:-[a-z]{0,8}o|--output|--remote-name)\b"
            r"|\bwget(?:\.exe)?(?=\s)[^|\n]{0,200}?\s-[a-z]{0,8}O"
            r"|" + _DOWNLOAD_COMMAND + r"(?:(?<![\d&>])1?>{1,2}(?!&)|&>{1,2})\s*"
            r"(?!(?:/dev/null|nul)(?![^\s\"'&|;<>]))[\"']?[^\s\"'&|;<>]"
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
        # start /b runs a program in the same console window instead of a new one, so nothing shows
        # that it runs. The switch may follow a title in quotes and other switches of start.
        re.compile(r"\bstart" + _START_OPTIONS + r"\s+/b\b", re.I),
        "HIGH",
        "hidden_program_start",
        55,
        "Command that starts a program without a window of its own in template",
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
    (
        # An address without a scheme in a form that only a network address has, with the host of
        # _HOST: a network-path reference that starts with `//` (RFC 3986, section 4.2), with any host,
        # userinfo, port and path; a host with a port, followed by a path when the host is a name, because
        # a file and a line, as main.py:42, have the form of a name and a port; and an IP address with a
        # path. A path of one or two digits after an IPv4 address is the length of a network prefix, as in
        # 10.0.0.0/8, and not a path. A name after a scheme is left out, so a URL is not reported twice.
        _AddressPattern([
            (r"(?<![\w:/])//" + _USERINFO + _HOST + r"(?:" + _PORT + r")?(?:" + _URL_PATH + r")?", "shorter host"),
            (r"(?<![\w:/])//" + _HOST + r"(?:" + _PORT + r")?(?:" + _URL_PATH + r")?", "shorter host"),
            (_ADDRESS_START + _IP_HOST + _PORT + r"(?:" + _URL_PATH + r")?", "plain"),
            (_ADDRESS_START + _HOST_NAME + _PORT + _URL_PATH, "host"),
            (_ADDRESS_START + _IP_HOST + r"(?!/\d{1,2}(?![^\s\"'<>)\]]))" + _URL_PATH, "plain"),
        ]),
        "MEDIUM",
        "hardcoded_url",
        25,
        "Hardcoded external address without a scheme embedded in template",
    ),
    (
        # A link without a scheme: a host name followed by a path, as in host.example/page. A dotted name
        # of code or prose has the same grammar, as tool.name/arguments or ASP.NET/C#, so this is a low
        # finding that does not change the verdict. A host name with a port and no path is left out,
        # because a file and a line, as main.py:42, have that form. A name inside a path,
        # after a scheme, after `//` or after `@`, as in an e-mail address, is left out.
        _AddressPattern([(r"(?<![\w@/.:-])" + _HOST_NAME + r"(?:" + _PORT + r")?" + _URL_PATH, "host")]),
        "LOW",
        "hardcoded_url",
        0,
        "Host name followed by a path, which may be a web address without a scheme",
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
# The parts of an address that the list above is compared with: the host, without userinfo, port and a
# dot at its end, and the path (RFC 3986, sections 3.2 and 3.3).
_ADDRESS_PARTS = re.compile(
    r"(?:[a-z][a-z0-9+.-]*:)?(?://)?(?:[^/?#@\s]*@)?(?P<host>\[[^\]]*\]|[^/?#:\s]*)(?::\d*)?(?P<path>[^?#\s]*)", re.I
)


def _is_benign_address(address: str) -> bool:
    """Whether an address is one of BENIGN_URL_DOMAINS: its host is the domain of an entry or a name
    below it, and its path starts with the path of the entry, when the entry has one. The domain is
    compared with the host, not looked for anywhere in the text, so `evil.example/huggingface.co` or
    `huggingface.co.evil.example` is not taken for it."""
    m = _ADDRESS_PARTS.match(address)
    host = m.group("host").rstrip(".").translate(_ASCII_FOLD).lower()
    path = m.group("path")
    for entry in BENIGN_URL_DOMAINS:
        domain, _, prefix = entry.partition("/")
        if (host == domain or host.endswith("." + domain)) and (
            not prefix or path == "/" + prefix or path.startswith("/" + prefix + "/")
        ):
            return True
    return False


# At most this many findings of one text rule are listed. Further places where the rule matches are
# counted, and the note `template_analysis_limit` gives their number, so that a long text with many
# matches, as a list of dotted names, costs time in proportion to its length.
_MAX_RULE_FINDINGS = 50


class _RuleFindings:
    """The findings of the text rules, with an index, so that the cost of adding one does not depend on
    how many there are already. A match is left out when a finding of the same category and snippet is
    listed, or when the snippet of a listed finding of the same category contains it, as the same command
    in the text of a branch and in the whole template. Each rule lists at most _MAX_RULE_FINDINGS
    findings; `unlisted` counts the other places where it matched, for each rule."""

    def __init__(self, findings: list[TemplateFinding]) -> None:
        self.findings = findings
        self.keys: set[tuple[str, str]] = set()
        self.snippets: dict[str, list[str]] = {}
        self.listed: dict[int, int] = {}
        self.unlisted: dict[int, set[tuple[str, str]]] = {}

    def add(self, rule: int, category: str, full_category: str, matched: str, finding: TemplateFinding) -> bool:
        key = (full_category, matched[:120])
        if key in self.keys:
            return False
        if self.listed.get(rule, 0) >= _MAX_RULE_FINDINGS:
            self.unlisted.setdefault(rule, set()).add(key)
            return False
        if any(matched[:80] in snippet for snippet in self.snippets.get(category, ())):
            return False
        self.keys.add(key)
        self.snippets.setdefault(category, []).append(finding.snippet)
        self.listed[rule] = self.listed.get(rule, 0) + 1
        self.findings.append(finding)
        return True

    def notes(self) -> list[str]:
        """Says, for each rule that reached the limit, how many more places it matched."""
        out = []
        for rule, keys in sorted(self.unlisted.items()):
            _, severity, category, _, _ = DIRECTIVE_RULES[rule]
            out.append(
                f"The text rule {category} ({severity}) matched {len(keys)} more places than the "
                f"{_MAX_RULE_FINDINGS} findings that one rule lists"
            )
        return out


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
    # How many identical notes of one template this finding stands for.
    count: int = 1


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
    for node in _below(ast):
        if not isinstance(node, (nodes.Output, nodes.Concat, nodes.Add)):
            continue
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
    findings: _RuleFindings,
    prefix: str = "",
    separators: list[int] | None = None,
    critical_spans: list[dict[str, list[tuple[int, int]]]] | None = None,
    joined: list[bool] | None = None,
    note: str = "",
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
    added_risk = 0
    # The text is also read as cmd and as a POSIX shell read it, so that characters that the shell
    # removes, such as the caret in ty^pe, do not hide a command. The positions of a match in such a
    # reading are mapped back to the text, so that the finding shows the text as it is written.
    # Each reading keeps its own list of critical matches, so that every list stays in the order of
    # the text.
    readings = [(text, None, ""), *_shell_readings(text)]
    reading_spans: list[dict[str, list[tuple[int, int]]]] = [{} for _ in readings]
    critical_spans.extend(reading_spans)
    for rule, (pat, severity, category, score, desc) in enumerate(DIRECTIVE_RULES):
        for (reading, to_text, quoting), spans in zip(readings, reading_spans, strict=True):
            for m in pat.finditer(reading):
                start, end = m.start(), m.end()
                if to_text is not None:
                    start, end = to_text(start, end)
                matched = text[start:end]
                if category == "hardcoded_url" and _is_benign_address(matched):
                    continue
                level, points, split = severity, score, ""
                if separators:
                    # A match may start or end at a separator. One that contains a separator is left
                    # out or reported one level lower.
                    first = bisect.bisect_right(separators, start)
                    last = bisect.bisect_left(separators, end - 1)
                    if first < last:
                        if split_before[last] == split_before[first]:
                            continue
                        level, points = _SPLIT_LEVEL[severity]
                        split = ". The command is split over several strings of the template"
                    start -= bisect.bisect_left(separators, start)
                    end -= bisect.bisect_left(separators, end)
                if severity == "CRITICAL" and category in _COVERED_BY_CRITICAL.values():
                    spans.setdefault(category, []).append((start, end))
                paired = _COVERED_BY_CRITICAL.get(category)
                if paired and _is_covered(critical_spans, paired, start, end):
                    continue
                full_cat = f"{prefix}{category}" if prefix else category
                finding = TemplateFinding(
                    severity=level,
                    category=full_cat,
                    description=f"{desc}{split}{quoting}{note}: {matched!r}",
                    snippet=matched[:120],
                )
                if findings.add(rule, category, full_cat, matched, finding):
                    added_risk += points
    return added_risk


def _scan_text_pieces(
    string_nodes: list[nodes.Node],
    adjacent: set[tuple[int, int]],
    findings: _RuleFindings,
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


# Limits of the evaluator for constant strings. A computed string longer than this is not used, and
# the evaluator stops after this many steps or after it has produced this many characters in total,
# so that a crafted template cannot make the analysis slow or large.
_MAX_FOLDED_CHARS = 64 * 1024
_MAX_FOLD_STEPS = 200_000
_MAX_FOLDED_TOTAL = 4 * 1024 * 1024
# Expressions and variables nested deeper than this are not computed, which keeps the evaluator
# within the recursion limit of Python.
_MAX_FOLD_DEPTH = 100
# The variable of a loop over a list of known values is read as at most this many of its items, and the
# uses of such variables are read as items while the text of the items read stays within this many
# characters in all.
_MAX_LOOP_ITEMS = 64
_MAX_LOOP_TEXT = 256 * 1024
# The fields of a %-style format and of the format method of a string. Only %s, %d, %i, %%, {} and {N}
# are computed. Any other field, for example one with a width, stops the evaluation of that string.
_PERCENT_FIELD = re.compile(r"%(.)", re.S)
_BRACE_FIELD = re.compile(r"\{(\d*)\}|\{\{|\}\}|[{}]")


def _bound_names(ast: nodes.Node) -> dict[str, nodes.Node]:
    """Returns the variables that the template binds exactly once, each with the expression or the
    `set` block that gives its value.

    A variable that is set more than once, or that is also a variable of another loop, a macro or a
    macro parameter, a `with` variable or an imported name, can have more than one value and is left
    out. The variable of a loop that no other statement binds is listed with its For node, as it holds
    the items of the loop in turn (`_Folder.items`); in a loop that calls itself with `recursive`, these
    are the items of its first level. A loop that unpacks its items is not listed. An attribute of a
    namespace is listed as `ns.attr` when the namespace is set once and the attribute gets one value,
    either as a keyword of `namespace()` or with `{% set ns.attr = ... %}`.
    """
    counts: dict[str, int] = {}
    values: dict[str, nodes.Node] = {}

    def bind(target: nodes.Node, value: nodes.Node | None) -> None:
        if isinstance(target, (nodes.Name, nodes.NSRef)):
            key = target.name if isinstance(target, nodes.Name) else f"{target.name}.{target.attr}"
            counts[key] = counts.get(key, 0) + (1 if value is not None else 2)
            if value is not None:
                values[key] = value
        else:
            for name in target.find_all(nodes.Name):
                counts[name.name] = counts.get(name.name, 0) + 2

    for n in ast.find_all((nodes.Assign, nodes.AssignBlock, nodes.For, nodes.Macro, nodes.CallBlock, nodes.With)):
        if isinstance(n, nodes.Assign):
            bind(n.target, n.node)
            if isinstance(n.target, nodes.Name) and _is_namespace(n.node):
                for kw in n.node.kwargs:
                    bind(nodes.NSRef(n.target.name, kw.key), kw.value)
        elif isinstance(n, nodes.AssignBlock):
            bind(n.target, n if n.filter is None else None)
        elif isinstance(n, nodes.For):
            bind(n.target, n)
        elif isinstance(n, nodes.With):
            for t in n.targets:
                bind(t, None)
        else:
            for a in n.args:
                bind(a, None)
            if isinstance(n, nodes.Macro):
                counts[n.name] = counts.get(n.name, 0) + 2
    for n in ast.find_all((nodes.Import, nodes.FromImport)):
        names = [n.target] if isinstance(n, nodes.Import) else [x if isinstance(x, str) else x[-1] for x in n.names]
        for name in names:
            counts[name] = counts.get(name, 0) + 2
    return {name: values[name] for name, c in counts.items() if c == 1 and name in values}


def _is_namespace(node: nodes.Node) -> bool:
    """Returns whether an expression is a call of `namespace()` with keywords only."""
    return (
        isinstance(node, nodes.Call)
        and isinstance(node.node, nodes.Name)
        and node.node.name == "namespace"
        and not (node.args or node.dyn_args or node.dyn_kwargs)
    )


def _macro_arguments(ast: nodes.Node) -> dict[int, tuple[nodes.Node | None, ...]]:
    """Returns, for each use of a macro parameter inside its macro, the arguments that the calls of
    the macro pass for it, with None for an argument that is not known. A parameter that the macro
    sets again, or that a macro inside it also has, is left out, and so is a macro that is called
    with `*args` or `**kwargs` or named anywhere else than in a call."""
    out: dict[int, tuple[nodes.Node | None, ...]] = {}
    macros = list(ast.find_all(nodes.Macro))
    if not macros:
        return out
    calls: dict[str, list[nodes.Call]] = {}
    for call in ast.find_all(nodes.Call):
        if isinstance(call.node, nodes.Name):
            calls.setdefault(call.node.name, []).append(call)
    named: dict[str, int] = {}
    for n in ast.find_all(nodes.Name):
        named[n.name] = named.get(n.name, 0) + 1
    for macro in macros:
        found = calls.get(macro.name, [])
        if not found or named.get(macro.name, 0) != len(found) or any(c.dyn_args or c.dyn_kwargs for c in found):
            continue
        inside = [n for b in macro.body for n in (b, *b.find_all((nodes.Name, nodes.NSRef, nodes.Macro)))]
        stored = {n.name for n in inside if isinstance(n, nodes.Name) and n.ctx != "load"}
        stored |= {a.name for n in inside if isinstance(n, nodes.Macro) for a in n.args}
        names = [a.name for a in macro.args]
        defaults = dict(zip(names[len(names) - len(macro.defaults) :], macro.defaults, strict=True))
        for i, name in enumerate(names):
            if name in stored:
                continue
            args = []
            for call in found:
                kw = [k.value for k in call.kwargs if k.key == name]
                args.append(call.args[i] if i < len(call.args) else kw[0] if kw else defaults.get(name))
            for use in inside:
                if isinstance(use, nodes.Name) and use.name == name and use.ctx == "load":
                    out[id(use)] = tuple(args)
    return out


class _Folder:
    """Computes strings that the template builds from constants only, without rendering it.

    It knows string and integer constants, lists of them, `~`, `+`, `%`, slices and indexes, the
    filters join, replace, reverse, lower, upper, trim, format and string, the string methods of the
    same names, and variables that the template binds once to such a value. The variable of a loop over
    such a list holds its items in turn: in the body of the loop it has the value of the item when the
    list has one item, and `items` gives every item, at most _MAX_LOOP_ITEMS of them.
    Anything else, such as a variable that comes from the caller, gives no value. Results are cached,
    and the work is bounded by _MAX_FOLD_STEPS, _MAX_FOLD_DEPTH, _MAX_FOLDED_CHARS and
    _MAX_FOLDED_TOTAL. `stopped` names the limits on the steps, on the total size, on the size of one
    string and on the items of a loop that the evaluator has reached.
    """

    def __init__(self, ast: nodes.Node) -> None:
        self.bound = _bound_names(ast)
        self.arguments = _macro_arguments(ast)
        self.cache: dict[int, str | int | list | None] = {}
        self.active: set[int] = set()
        self.steps = 0
        self.produced = 0
        self.stopped: set[str] = set()
        self.loop_of = self._loop_variables(ast)
        # The characters of the items that `items` has given out, for all the uses of loop variables.
        self.items_given = 0

    def _loop_variables(self, ast: nodes.Node) -> dict[int, nodes.For]:
        """Returns, for each use of the variable of a loop over a list written in the template or over a
        variable bound to a value, the loop. The uses in the body of the loop hold an item
        (jinja2/compiler.py, visit_For); after the loop the name is that of the caller. The uses in the
        filter of the loop, which only selects items, are not read."""
        loops = [
            v for v in self.bound.values() if isinstance(v, nodes.For) and (
                isinstance(v.iter, (nodes.List, nodes.Tuple))
                or isinstance(v.iter, nodes.Name) and not isinstance(self.bound.get(v.iter.name), (nodes.For, type(None)))
            )
        ]
        if not loops:
            return {}
        names = {loop.target.name for loop in loops}
        below = _below(ast)
        order = {id(n): i for i, n in enumerate(below)}
        uses: dict[str, list[tuple[int, nodes.Name]]] = {}
        for i, n in enumerate(below):
            if isinstance(n, nodes.Name) and n.ctx == "load" and n.name in names:
                uses.setdefault(n.name, []).append((i, n))
        out: dict[int, nodes.For] = {}
        for loop in loops:
            found = uses.get(loop.target.name, [])
            places = [i for i, _ in found]
            if loop.body:
                low, high = order[id(loop.body[0])], _last_place(loop.body[-1], order)
                for j in range(bisect.bisect_left(places, low), bisect.bisect_right(places, high)):
                    out[id(found[j][1])] = loop
        return out

    def items(self, node: nodes.Node) -> list | None:
        """Returns the items that the variable of a loop over a list of known values holds in turn, at
        most _MAX_LOOP_ITEMS of them, or None for any other expression. Once the items given out for
        all uses together reach _MAX_LOOP_TEXT characters, a use gets None."""
        loop = self.loop_of.get(id(node))
        found = None if loop is None else self.fold(loop.iter)
        if not isinstance(found, list):
            return None
        if len(found) > _MAX_LOOP_ITEMS:
            self.stopped.add("items")
            found = found[:_MAX_LOOP_ITEMS]
        size = sum(len(str(item)) for item in found)
        if self.items_given + size > _MAX_LOOP_TEXT:
            self.stopped.add("item text")
            return None
        self.items_given += size
        return found

    def fold(self, node: nodes.Node | None) -> str | int | list | None:
        if node is None:
            return None
        key = id(node)
        if key in self.cache:
            return self.cache[key]
        if key in self.active or len(self.active) >= _MAX_FOLD_DEPTH:
            return None
        if self.steps >= _MAX_FOLD_STEPS or self.produced >= _MAX_FOLDED_TOTAL:
            self.stopped.add("steps" if self.steps >= _MAX_FOLD_STEPS else "size")
            return None
        self.steps += 1
        self.active.add(key)
        try:
            value = self._fold(node)
        except (TypeError, ValueError, IndexError, OverflowError):
            value = None
        finally:
            self.active.discard(key)
        if isinstance(value, (str, list)):
            if len(value) > _MAX_FOLDED_CHARS:
                value = self._too_long()
            else:
                self.produced += len(value)
        self.cache[key] = value
        return value

    def computed_strings(self, ast: nodes.Node) -> list[str]:
        """Returns the strings that the template computes from constants.

        For each printed block whose parts are all known, such as `{{ a }} {{ b }}` with two
        variables bound to strings, the printed text is returned. For any other expression, the value
        of each largest expression with a known string value is returned. Strings that are written as
        one constant are left out, because the other checks read them already.
        """
        out: list[str] = []
        stack: list[nodes.Node] = [ast]
        while stack:
            n = stack.pop()
            if _is_string_node(n) or isinstance(n, nodes.Name):
                continue
            if isinstance(n, nodes.Output):
                if not all(_is_string_node(c) for c in n.nodes):
                    value = self._concat(n.nodes)
                    if value is not None and self.produced + len(value) <= _MAX_FOLDED_TOTAL:
                        self.produced += len(value)
                        out.append(value)
                        continue
                    if value is not None:
                        self.stopped.add("size")
            elif isinstance(n, nodes.Expr):
                value = self.fold(n)
                if isinstance(value, str):
                    out.append(value)
                    continue
                if isinstance(value, list):
                    continue
            stack.extend(n.iter_child_nodes())
        return out

    def _strings(self, items: list[nodes.Node]) -> list | None:
        out = []
        for item in items:
            value = self.fold(item)
            if value is None:
                return None
            out.append(value)
        return out

    def _fold(self, node: nodes.Node) -> str | int | list | None:
        if isinstance(node, nodes.TemplateData):
            return node.data
        if isinstance(node, nodes.Const):
            value = node.value
            return value if isinstance(value, (str, int)) and not isinstance(value, bool) else None
        if isinstance(node, (nodes.List, nodes.Tuple)):
            return self._strings(node.items)
        if isinstance(node, nodes.Name) and id(node) in self.arguments:
            # A parameter of a macro has a value when every call passes the same known value.
            found = [self.fold(a) for a in self.arguments[id(node)]]
            return found[0] if all(v is not None and v == found[0] for v in found) else None
        found = _attribute(node)
        if found is not None and isinstance(found[0], nodes.Name):
            if not _is_namespace(self.bound.get(found[0].name)):
                return None
            return self._value(self.bound.get(f"{found[0].name}.{found[1]}"))
        if isinstance(node, nodes.Name) and id(node) in self.loop_of:
            # The variable of a loop over a list of one item has the value of that item.
            found = self.fold(self.loop_of[id(node)].iter)
            return found[0] if isinstance(found, list) and len(found) == 1 else None
        if isinstance(node, nodes.Name):
            return self._value(self.bound.get(node.name))
        if isinstance(node, (nodes.Neg, nodes.Pos)):
            value = self.fold(node.node)
            return (-value if isinstance(node, nodes.Neg) else value) if isinstance(value, int) else None
        if isinstance(node, nodes.Concat):
            return self._concat(node.nodes)
        if isinstance(node, nodes.Add):
            left, right = self.fold(node.left), self.fold(node.right)
            if type(left) is type(right) and isinstance(left, (str, int, list)):
                if isinstance(left, int) or len(left) + len(right) <= _MAX_FOLDED_CHARS:
                    return left + right
                return self._too_long()
            return None
        if isinstance(node, nodes.Mod):
            left = self.fold(node.left)
            right = self.fold(node.right)
            if isinstance(left, str) and right is not None:
                return self._percent(left, right if isinstance(right, list) and isinstance(node.right, nodes.Tuple) else [right])
            return None
        if isinstance(node, nodes.Getitem):
            return self._getitem(node)
        if isinstance(node, nodes.Filter) and node.node is not None:
            return self._call(node.name, node.node, node.args, node.kwargs, node.dyn_args or node.dyn_kwargs, True)
        method = _method(node)
        if method is not None:
            return self._call(method[1], method[0], node.args, node.kwargs, node.dyn_args or node.dyn_kwargs, False)
        return None

    def _value(self, value: nodes.Node | None) -> str | int | list | None:
        """Returns the value of a variable that is bound to an expression or to a `set` block. The
        variable of a loop has more than one value, which `items` gives."""
        if isinstance(value, nodes.For):
            return None
        if isinstance(value, nodes.AssignBlock):
            if not all(isinstance(b, nodes.Output) for b in value.body):
                return None
            return self._concat([c for b in value.body for c in b.nodes])
        return self.fold(value)

    def _concat(self, items: list[nodes.Node]) -> str | None:
        values = self._strings(items)
        if values is None or any(isinstance(v, list) for v in values):
            return None
        if sum(len(str(v)) for v in values) > _MAX_FOLDED_CHARS:
            return self._too_long()
        return "".join(str(v) for v in values)

    def _getitem(self, node: nodes.Getitem) -> str | int | list | None:
        base = self.fold(node.node)
        if not isinstance(base, (str, list)):
            return None
        if isinstance(node.arg, nodes.Slice):
            parts = []
            for part in (node.arg.start, node.arg.stop, node.arg.step):
                value = None if part is None else self.fold(part)
                if part is not None and not isinstance(value, int):
                    return None
                parts.append(value)
            if parts[2] == 0:
                return None
            return base[slice(*parts)]
        index = self.fold(node.arg)
        return base[index] if isinstance(index, int) and -len(base) <= index < len(base) else None

    def _call(self, name: str, target: nodes.Node, args: list, kwargs: list, dynamic: object, is_filter: bool):
        if kwargs or dynamic:
            return None
        base = self.fold(target)
        values = self._strings(args)
        if base is None or values is None:
            return None
        if name == "join" and is_filter and isinstance(base, list) and len(values) <= 1:
            sep = values[0] if values else ""
            return self._join(sep, base)
        if name == "join" and not is_filter and isinstance(base, str) and len(values) == 1 and isinstance(values[0], list):
            return self._join(base, values[0])
        if name == "reverse" and is_filter and not values and isinstance(base, (str, list)):
            return base[::-1]
        if name == "string" and is_filter and not values and isinstance(base, (str, int)):
            return str(base)
        if not isinstance(base, str):
            return None
        if name in ("lower", "upper") and not values:
            return base.lower() if name == "lower" else base.upper()
        if (name == "trim" and is_filter or name == "strip" and not is_filter) and len(values) <= 1:
            if values and not isinstance(values[0], str):
                return None
            return base.strip(values[0] if values else None)
        if name == "replace" and 2 <= len(values) <= 3:
            old, new = values[0], values[1]
            count = values[2] if len(values) == 3 else -1
            if not (isinstance(old, str) and isinstance(new, str) and isinstance(count, int)):
                return None
            hits = base.count(old) if count < 0 else min(count, base.count(old))
            if len(base) + hits * (len(new) - len(old)) > _MAX_FOLDED_CHARS:
                return self._too_long()
            return base.replace(old, new, count)
        if name == "format":
            return self._percent(base, values) if is_filter else self._braces(base, values)
        return None

    def _join(self, sep: str | int | list, items: list) -> str | None:
        if not isinstance(sep, str) or any(isinstance(i, list) for i in items):
            return None
        if sum(len(str(i)) for i in items) + len(sep) * max(len(items) - 1, 0) > _MAX_FOLDED_CHARS:
            return self._too_long()
        return sep.join(str(i) for i in items)

    def _percent(self, text: str, values: list) -> str | None:
        """Computes `text % values` for the conversions %s, %d, %i and %%."""
        out: list[str] = []
        size = 0
        pos = 0
        args = iter(values)
        for m in _PERCENT_FIELD.finditer(text):
            conv = m.group(1)
            if conv == "%":
                piece = "%"
            else:
                value = next(args, None)
                if not (conv == "s" and isinstance(value, (str, int)) or conv in "di" and isinstance(value, int)):
                    return None
                piece = str(value)
            out += (text[pos : m.start()], piece)
            size += m.start() - pos + len(piece)
            pos = m.end()
            if size > _MAX_FOLDED_CHARS:
                return self._too_long()
        if next(args, None) is not None or "%" in text[pos:]:
            return None
        out.append(text[pos:])
        return self._sized("".join(out))

    def _braces(self, text: str, values: list) -> str | None:
        """Computes `text.format(*values)` for the fields {} and {N}."""
        out: list[str] = []
        size = 0
        pos = 0
        auto = 0
        for m in _BRACE_FIELD.finditer(text):
            token = m.group(0)
            if token in ("{{", "}}"):
                piece = token[0]
            elif m.group(1) is None:
                return None
            else:
                index = int(m.group(1)) if m.group(1) else auto
                auto += 1
                if index >= len(values) or isinstance(values[index], list):
                    return None
                piece = str(values[index])
            out += (text[pos : m.start()], piece)
            size += m.start() - pos + len(piece)
            pos = m.end()
            if size > _MAX_FOLDED_CHARS:
                return self._too_long()
        out.append(text[pos:])
        return self._sized("".join(out))

    def _sized(self, text: str) -> str | None:
        return text if len(text) <= _MAX_FOLDED_CHARS else self._too_long()

    def _too_long(self) -> None:
        """Records that a computed string was longer than _MAX_FOLDED_CHARS, and gives no value."""
        self.stopped.add("long")
        return None


def _is_benign(s: str) -> bool:
    """Returns whether a string in a test is a common structural word or too short to be a trigger."""
    s = s.strip()
    return (
        not s
        or s.lower() in BENIGN_CONDITION_LITERALS
        or s.startswith(("<|", "[", "</", "{", "<tool", "<think", "<audio", "<image", "<video", "\\n"))
        or len(s) < 4
    )


# The names and keys that hold the text of a message. A test that names one of them reads the content.
_CONTENT_NAMES = frozenset({"content", "arguments", "prompt", "query"})
# At most this many strings are carried with a variable that holds a value derived from the content.
_MAX_CARRIED_LITERALS = 32
# The values of variables are followed through at most this many passes over the template.
_MAX_FLOW_PASSES = 8
# A set inside a part of a chain of elif parts reads the negated tests of at most this many parts
# before it one by one. The tests of the parts before those are read together.
_MAX_CHAIN_TESTS = 32
# Numbers that a test of a length or a position commonly uses for an empty or a single value. A
# comparison of a value derived from the content with any other number is reported like a string.
_PLAIN_NUMBERS = frozenset({-1, 0, 1})

# Filters whose arguments name a test, a filter or an attribute and are not compared with the content.
_NAMING_FILTERS = frozenset({"selectattr", "rejectattr", "select", "reject", "map", "groupby"})

# A literal is a string, or a number that a value derived from the content is compared with.
_Literal = tuple[str, bool]


def _attribute(node: nodes.Node) -> tuple[nodes.Node, str] | None:
    """Returns the value and the name of `x.name` and of `x['name']`. Jinja reads the two the same
    way unless the value has both an item and an attribute of that name: `x.name` looks for the
    attribute first and then for the item, and `x['name']` for the item first and then for the
    attribute (jinja2/sandbox.py, SandboxedEnvironment.getattr and getitem; jinja2/environment.py,
    Environment.getattr and getitem). So `loop['last']` is `loop.last`, `ns['x']` is `ns.x` and
    `'-'['join']` is the join method, as a loop, a namespace and a string have no such items
    (jinja2/runtime.py, LoopContext; jinja2/utils.py, Namespace)."""
    if isinstance(node, nodes.Getattr):
        return node.node, node.attr
    if isinstance(node, nodes.Getitem) and isinstance(node.arg, nodes.Const) and isinstance(node.arg.value, str):
        return node.node, node.arg.value
    return None


def _path_key(node: nodes.Node) -> str | None:
    """Returns a key for an expression that names a value by a path, such as `message` or
    `messages[0]`, so that two such expressions can be compared. `x['name']` has the key of `x.name`
    (`_attribute`). None for any other expression."""
    if isinstance(node, nodes.Name):
        return node.name
    found = _attribute(node)
    if found is not None:
        base = _path_key(found[0])
        return None if base is None else f"{base}.{found[1]}"
    if isinstance(node, nodes.Getitem) and isinstance(node.arg, nodes.Const):
        base = _path_key(node.node)
        return None if base is None else f"{base}[{node.arg.value!r}]"
    return None


# The expressions that `_path_key` names by a path.
_PATHS = (nodes.Name, nodes.Getattr, nodes.Getitem)


def _field_of(node: nodes.Node, names: frozenset[str] | set[str]) -> nodes.Node | None:
    """Returns the message in `message.role`, `message['role']` or `message.get('role')` when the field is
    in `names`."""
    found = _field_name(node)
    return found[0] if found is not None and found[1] in names else None


# The field of a content part that names its kind, as {"type": "text", "text": ...} or
# {"type": "image_url", ...} in the messages that llama.cpp passes to a template
# (common/chat.cpp, common_chat_msg_content_part and its JSON form).
_PART_TYPE_FIELD = "type"


# What a value is with respect to the conversation. `_LIST` is the list of messages, or a list of the same
# messages in another order or a part of them. `_ITEM` is the message of the current pass of a loop over
# such a list, `_FIXED` a message at a place counted from the start, as `messages[0]`, and `_MESSAGE` any
# other single message of it, which can be the last one. `_LENGTH` is the number of messages, `_RANGE` a
# range up to such a number, `_INDEX` the index of the current message in such a range or in a loop over
# the list, and `_LOOP` the `loop` variable of a loop over the list. `_OTHER` is anything else, as a field
# of a message, a string or a list of the contents.
_LIST, _ITEM, _FIXED, _MESSAGE, _LENGTH, _RANGE, _INDEX, _LOOP, _OTHER = (
    "list", "item", "fixed", "message", "length", "range", "index", "loop", "other",
)
# A list of messages that need not keep the order of the conversation from its first message, as
# `messages[-1:]`, `messages | reverse` or a list that the template writes. Only `messages`, a slice of it
# that starts at a place counted from the start and steps forward, and the list filter of such a list
# keep it; an index counted from the start selects a fixed message only in those.
_ANY_ORDER = "any order"
# A mapping that the template builds without reading a message, and a list of such mappings.
_MAPPING, _MAPPINGS = "mapping", "mappings"
_LISTS = frozenset([_LIST, _MAPPINGS, _ANY_ORDER])
_NO_NATURE: frozenset[str] = frozenset()
_JUST_OTHER = frozenset([_OTHER])
_WHOLE_MESSAGE = frozenset([_ITEM, _FIXED, _MESSAGE, _MAPPING])
# Values that select from the conversation or count it without being a part of it that is printed.
_SELECTORS = frozenset([_FIXED, _LENGTH, _RANGE, _INDEX, _LOOP])
# Filters that return the items of a list as they are, in another order or a part of them, and filters
# that return one item of it (jinja2/filters.py: do_reverse, do_list, do_sort, do_unique, select,
# reject, selectattr, rejectattr, do_default; do_first, do_last, do_random). Every other filter returns a
# value made from the items, as map, join, tojson or batch, which is not a message. Of the first group,
# only list returns all the items in their order (do_list).
_SAME_ITEMS_FILTERS = frozenset({"reverse", "list", "sort", "unique", "select", "reject", "selectattr", "rejectattr"})
_SAME_ORDER_FILTERS = frozenset({"list"})
_DEFAULT_FILTERS = frozenset({"default", "d"})
_ONE_ITEM_FILTERS = frozenset({"first", "last", "random"})
_COUNT_FILTERS = frozenset({"length", "count"})


def _field_name(node: nodes.Node) -> tuple[nodes.Node, str] | None:
    """Returns the mapping and the key of an expression that reads one field of a mapping: `x.key`,
    `x['key']` (`_attribute`) or `x.get('key')`, the method of a dict that Jinja lets a template call."""
    found = _attribute(node)
    if found is not None:
        return found
    method = _method(node)
    if (
        method is not None and method[1] == "get"
        and node.args and isinstance(node.args[0], nodes.Const) and isinstance(node.args[0].value, str)
        and not node.kwargs and node.dyn_args is None and node.dyn_kwargs is None
    ):
        return method[0], node.args[0].value
    return None


def _attribute_keys(node: nodes.Node, carries_content: Callable[[nodes.Node], bool]) -> set[int]:
    """Returns the constants that name an attribute in an expression, as 'name' in `x['name']` when `x`
    does not carry the content or the subscript is called as a method. Jinja looks the item up first and
    reads the attribute only when the value has no such item (jinja2/sandbox.py and
    jinja2/environment.py, getitem), so in a value that carries the content, as `{message.content: 1}`,
    the name is a string that the expression looks for in the content."""
    below = [node, *_below(node)]
    called = {id(c.node) for c in below if isinstance(c, nodes.Call)}
    return {
        id(n.arg) for n in below
        if isinstance(n, nodes.Getitem) and _attribute(n) is not None
        and (id(n) in called or not carries_content(n.node))
    }


def _method(node: nodes.Node) -> tuple[nodes.Node, str] | None:
    """Returns the value and the name of the method in a call of a method, as `x.join(...)` or
    `x['join'](...)` (`_attribute`)."""
    return _attribute(node.node) if isinstance(node, nodes.Call) else None


# Nodes that hold a fixed value, which is never a message.
_PLAIN_VALUES = (nodes.Const, nodes.TemplateData)
# What a constant reads: no content and no names.
_NOTHING_READ: tuple[bool, frozenset[tuple[str, ...]]] = (False, frozenset())


class _Messages:
    """Tells for each expression what it is with respect to the conversation, by the binding that each
    name refers to and not by how the name is spelled.

    The scoping is that of Jinja (jinja2/idtracking.py and compiler.py): a loop, a macro, a call block and
    a `with` block open a scope of their own, a `set` binds a name in the innermost scope from that point
    on, an if opens none, so after it a name has the values of all its parts, and a `set` inside a loop is
    gone in the next pass. A macro reads its parameters, which have the values of the arguments at all
    its calls, and the names of the template, with any value that the template gives them. The global
    `messages` is the list of messages, and so is a value that a filter or a slice makes from it with the
    same items (`_SAME_ITEMS_FILTERS`). An item of such a list is a message: the variable of a loop over it,
    the list at an index, as `messages[0]` or `messages[messages|length - 1]`, or one item that a filter
    returns, as `messages|last`. The variable of a loop over the list, and the list at the index of the
    current pass, as `messages[loop.index0]` or `messages[i]` in a loop over `range(messages|length)`, is
    the current message. A name that the template binds again, with `set`, `with`, a macro parameter or
    another loop, has the value it is bound to there, as `message.content`, which is not a message. The
    values are followed until nothing changes, at most _MAX_FLOW_PASSES times; `stopped` says whether
    this limit was reached."""

    def __init__(self, ast: nodes.Node) -> None:
        self.macros = {m.name: m for m in ast.find_all(nodes.Macro)}
        self.calls: dict[str, list[nodes.Call]] = {}
        for call in ast.find_all(nodes.Call):
            if isinstance(call.node, nodes.Name) and call.node.name in self.macros:
                self.calls.setdefault(call.node.name, []).append(call)
        self.names: dict[int, frozenset[str]] = {}
        self.cache: dict[int, frozenset[str]] = {}
        # The namespace attributes of the template: those that it sets and the keywords of namespace().
        self.ns_keys = {(t.name, t.attr) for t in ast.find_all(nodes.NSRef)} | {
            (a.target.name, kw.key) for a in ast.find_all(nodes.Assign)
            if isinstance(a.target, nodes.Name) and _is_namespace(a.node) for kw in a.node.kwargs
        }
        # The values of the parameters of each macro, of the namespace attributes and of the names that the
        # template binds at its top level, as a macro sees them.
        self.params: dict[tuple[str, str], frozenset[str]] = {}
        self.attrs: dict[tuple[str, str], frozenset[str]] = {}
        self.top: dict[str, frozenset[str]] = {}
        self.stopped = False
        # Equal sets of kinds are kept once, so that a template with many names keeps few sets.
        self._interned: dict[frozenset[str], frozenset[str]] = {}
        self._frames: list[dict[str, frozenset[str]]] | None = None
        state = None
        for _ in range(_MAX_FLOW_PASSES):
            # Whether this pass used what the pass before found out about namespace attributes, macro
            # parameters and the names that macros read. When it did not, one pass is enough.
            self._used_prior = False
            self.names, self.cache = {}, {}
            self._new_attrs: dict[tuple[str, str], frozenset[str]] = {}
            self._new_top: dict[str, frozenset[str]] = {}
            frame: dict[str, frozenset[str]] = {}
            self._body(ast.body, [frame])
            for name, value in frame.items():
                self._new_top[name] = self._new_top.get(name, _NO_NATURE) | value
            self.cache = {}
            params = self._param_values()
            now = (params, self._new_attrs, self._new_top)
            if now == state or not self._used_prior:
                break
            state = now
            self.params, self.attrs, self.top = params, dict(self._new_attrs), dict(self._new_top)
        else:
            self.stopped = True
        self.cache = {}

    # The walk over the statements, which binds names in the scopes as Jinja does.

    def _lookup(self, name: str, frames: list[dict[str, frozenset[str]]]) -> frozenset[str]:
        for frame in reversed(frames):
            if name in frame:
                return frame[name]
        return frozenset([_LIST]) if name == _MESSAGES_NAME else _JUST_OTHER

    def _expr(self, expr: nodes.Node | None, frames: list[dict[str, frozenset[str]]]) -> frozenset[str]:
        """Records the value of each name that the expression reads, and returns the value of the
        expression."""
        if expr is None:
            return _JUST_OTHER
        # The names are looked up in the scopes while the expression is worked out, in one walk.
        self.cache, self._frames = {}, frames
        try:
            return self.nature(expr)
        finally:
            self._frames = None

    def _bind(self, target: nodes.Node, value: nodes.Node | None, frame: dict[str, frozenset[str]],
              frames: list[dict[str, frozenset[str]]]) -> None:
        if isinstance(target, nodes.NSRef):
            key = (target.name, target.attr)
            self._new_attrs[key] = self._new_attrs.get(key, _NO_NATURE) | self._expr(value, frames)
        elif isinstance(target, nodes.Name):
            frame[target.name] = self._expr(value, frames)
            if value is not None and _is_namespace(value):
                for kw in value.kwargs:
                    key = (target.name, kw.key)
                    self._new_attrs[key] = self._new_attrs.get(key, _NO_NATURE) | self._expr(kw.value, frames)
        elif isinstance(target, nodes.Tuple):
            items = value.items if isinstance(value, (nodes.Tuple, nodes.List)) else None
            for i, t in enumerate(target.items):
                self._bind(t, items[i] if items is not None and len(items) == len(target.items) else None, frame, frames)

    def _body(self, body: list[nodes.Node], frames: list[dict[str, frozenset[str]]]) -> None:
        for n in body:
            self._statement(n, frames)

    def _statement(self, n: nodes.Node, frames: list[dict[str, frozenset[str]]]) -> None:
        frame = frames[-1]
        if isinstance(n, nodes.Assign):
            if not isinstance(n.target, (nodes.Name, nodes.NSRef)):
                self._expr(n.node, frames)
            self._bind(n.target, n.node, frame, frames)
        elif isinstance(n, nodes.AssignBlock):
            self._body(n.body, frames)
            self._bind(n.target, None, frame, frames)
        elif isinstance(n, nodes.If):
            self._expr(n.test, frames)
            for part in n.elif_:
                self._expr(part.test, frames)
            # Each part binds into a layer of its own above the scope, so that only the names that a part
            # binds are merged afterwards. A name that a part leaves alone keeps its value from before.
            layers = []
            for body in [n.body, *(p.body for p in n.elif_), n.else_]:
                layer: dict[str, frozenset[str]] = {}
                self._body(body, [*frames, layer])
                layers.append(layer)
            if not n.else_:
                layers.append({})
            for name in {k for layer in layers for k in layer}:
                frame[name] = frozenset().union(
                    *(layer[name] if name in layer else self._lookup(name, frames) for layer in layers)
                )
        elif isinstance(n, nodes.For):
            over = self._expr(n.iter, frames)
            target = (frozenset([_ITEM]) if _LIST in over else _NO_NATURE) | (
                frozenset([_INDEX]) if _RANGE in over else _NO_NATURE
            ) | (frozenset([_MAPPING]) if _MAPPINGS in over else _NO_NATURE) | (
                _JUST_OTHER if over - _LISTS - {_RANGE} or not over else _NO_NATURE
            )
            inner: dict[str, frozenset[str]] = {"loop": frozenset([_LOOP]) if over & {_LIST, _RANGE} else _JUST_OTHER}
            self._bind_loop(n.target, target, inner)
            if n.test is not None:
                self._expr(n.test, [*frames, inner])
            self._body(n.body, [*frames, inner])
            self._body(n.else_, [*frames, {}])
        elif isinstance(n, nodes.With):
            inner = {}
            for t, v in zip(n.targets, n.values, strict=False):
                self._bind(t, v, inner, frames)
            self._body(n.body, [*frames, inner])
        elif isinstance(n, nodes.Macro):
            self._used_prior = True
            frame[n.name] = _JUST_OTHER
            inner = {a.name: self.params.get((n.name, a.name), _JUST_OTHER) for a in n.args}
            for d in n.defaults:
                self._expr(d, frames)
            # A macro reads the names of the template when it is called, so it sees any value that the
            # template gives them.
            self._body(n.body, [self.top, inner])
        elif isinstance(n, nodes.CallBlock):
            self._expr(n.call, frames)
            inner = {a.name: _JUST_OTHER for a in n.args}
            self._body(n.body, [*frames, inner])
        else:
            for c in n.iter_child_nodes():
                if isinstance(c, nodes.Stmt):
                    self._statement(c, frames)
                else:
                    self._expr(c, frames)

    @staticmethod
    def _bind_loop(target: nodes.Node, value: frozenset[str], frame: dict[str, frozenset[str]]) -> None:
        if isinstance(target, nodes.Name):
            frame[target.name] = value
        else:
            # Unpacking an item, as in `for key, value in items`, gives parts of it, not messages.
            for name in target.find_all(nodes.Name):
                frame[name.name] = _JUST_OTHER

    def _param_values(self) -> dict[tuple[str, str], frozenset[str]]:
        """Returns the value of each macro parameter: the values of the arguments at all its calls, or of
        its default when a call leaves it out."""
        out: dict[tuple[str, str], frozenset[str]] = {}
        for name, macro in self.macros.items():
            names = [a.name for a in macro.args]
            defaults = dict(zip(names[len(names) - len(macro.defaults) :], macro.defaults, strict=True))
            for i, param in enumerate(names):
                value = _NO_NATURE
                for call in self.calls.get(name, []):
                    kw = [k.value for k in call.kwargs if k.key == param]
                    arg = call.args[i] if i < len(call.args) else kw[0] if kw else defaults.get(param)
                    value |= _JUST_OTHER if arg is None or call.dyn_args or call.dyn_kwargs else self.nature(arg)
                out[(name, param)] = value or _JUST_OTHER
        return out

    # What an expression is, from the values of the names that it reads.

    def nature(self, node: nodes.Node | None) -> frozenset[str]:
        """Returns what an expression is. The parts of an expression are worked out before it, without
        recursion, so a long chain such as `a + b + c + ...` stays within the recursion limit."""
        if node is None or isinstance(node, _PLAIN_VALUES):
            return _JUST_OTHER
        cache = self.cache
        if id(node) not in cache:
            stack: list[tuple[nodes.Node, bool]] = [(node, False)]
            while stack:
                n, ready = stack.pop()
                if id(n) in cache:
                    continue
                if not ready:
                    stack.append((n, True))
                    # A constant is never a message and is not kept, so a long literal costs no memory.
                    stack.extend(
                        (c, False) for c in n.iter_child_nodes()
                        if not isinstance(c, _PLAIN_VALUES) and id(c) not in cache
                    )
                    continue
                found = self._nature(n)
                cache[id(n)] = self._interned.setdefault(found, found)
        return cache[id(node)]

    def _nature(self, n: nodes.Node) -> frozenset[str]:
        """What a node is, from what its parts are, which are known already."""
        if isinstance(n, nodes.Name):
            if self._frames is not None and n.ctx == "load":
                found = self.names.get(id(n), _NO_NATURE) | self._lookup(n.name, self._frames)
                self.names[id(n)] = self._interned.setdefault(found, found)
            return self.names.get(id(n), _JUST_OTHER)
        found = _attribute(n)
        if found is not None and isinstance(found[0], nodes.Name) and (found[0].name, found[1]) in self.ns_keys:
            self._used_prior = True
            # An attribute of a namespace has the values that the template sets it to; before any is
            # known, it adds none.
            return self.attrs.get((found[0].name, found[1]), _NO_NATURE)
        if found is not None and found[1] == "index0" and _LOOP in self.nature(found[0]):
            return frozenset([_INDEX])
        if isinstance(n, nodes.Getitem) and found is None:
            base = self.nature(n.node)
            out = _JUST_OTHER if base - _LISTS else _NO_NATURE
            if _MAPPINGS in base:
                out |= {_MAPPINGS if isinstance(n.arg, nodes.Slice) else _MAPPING}
            if _LIST in base:
                if isinstance(n.arg, nodes.Slice):
                    out |= {_LIST} | base & {_ANY_ORDER} | ({_ANY_ORDER} if _reorders(n.arg) else set())
                elif _counted_from_start(n.arg) and _ANY_ORDER not in base:
                    out |= {_FIXED}
                else:
                    index = self.nature(n.arg)
                    out |= {_ITEM if index == {_INDEX} else _MESSAGE}
            return out
        if isinstance(n, nodes.Filter) and n.node is not None:
            base = self.nature(n.node)
            rest = _JUST_OTHER if base - _LISTS else _NO_NATURE
            if n.name in _SAME_ITEMS_FILTERS:
                return base & _LISTS | rest | ({_ANY_ORDER} if _LIST in base and n.name not in _SAME_ORDER_FILTERS else set())
            if n.name in _DEFAULT_FILTERS:
                return base | _JUST_OTHER if n.args else base
            if n.name in _ONE_ITEM_FILTERS and base & _LISTS:
                return frozenset([_MESSAGE] if _LIST in base else []) | ({_MAPPING} if _MAPPINGS in base else set()) | rest
            if n.name in _COUNT_FILTERS and _LIST in base:
                return frozenset([_LENGTH])
            return _JUST_OTHER
        if isinstance(n, nodes.Dict):
            # A mapping that the template builds, as {'role': m.role, 'content': m.content}, is a copy of a
            # message when it reads one.
            reads = any(self.cache.get(id(x), _NO_NATURE) & {_ITEM, _FIXED, _MESSAGE} for x in _below(n))
            return frozenset([_MESSAGE if reads else _MAPPING])
        if isinstance(n, (nodes.List, nodes.Tuple)):
            # A list of messages or of copies of them is a list of messages; a list of other mappings is a
            # list of mappings. An empty list adds no kind of item.
            items = frozenset().union(*(self.nature(i) for i in n.items))
            if items <= {_ITEM, _FIXED, _MESSAGE}:
                return frozenset([_LIST, _ANY_ORDER]) if items else _NO_NATURE
            return frozenset([_MAPPINGS]) if items <= _WHOLE_MESSAGE else _JUST_OTHER
        if isinstance(n, nodes.Call) and isinstance(n.node, nodes.Name) and n.node.name == "range":
            return frozenset([_RANGE]) if any(_LENGTH in self.nature(a) for a in n.args) else _JUST_OTHER
        if isinstance(n, (nodes.Sub, nodes.Add)):
            both = self.nature(n.left) | self.nature(n.right)
            if _LENGTH in both:
                return frozenset([_LENGTH])
            # Two lists added are one list with the items of both.
            if isinstance(n, nodes.Add) and both <= _LISTS:
                return both
            return _JUST_OTHER
        if isinstance(n, nodes.CondExpr):
            return self.nature(n.expr1) | self.nature(n.expr2)
        if isinstance(n, nodes.Or):
            return self.nature(n.left) | self.nature(n.right)
        if isinstance(n, nodes.And):
            return self.nature(n.right) | _JUST_OTHER
        return _JUST_OTHER

    def is_message(self, node: nodes.Node) -> bool:
        """Whether an expression is one whole message, as a mapping, and nothing else."""
        found = self.nature(node)
        return bool(found) and found <= _WHOLE_MESSAGE

    def is_current(self, node: nodes.Node) -> bool:
        """Whether an expression is the message of the current pass of a loop over the messages."""
        return self.nature(node) == {_ITEM}

    def over_messages(self, loop: nodes.For) -> bool:
        """Whether a loop goes over the messages, or over the indexes of the messages."""
        return bool(self.nature(loop.iter) & {_LIST, _RANGE})

    def reads_messages(self, node: nodes.Node) -> bool:
        """Whether an expression reads the list of messages or a message that can be the last one. A
        message at a place counted from the start, as `messages[0]`, the number of messages and an index
        only select or count, and what they are made from is not read further."""
        # One walk from the parts to the whole. The kinds that it works out are dropped afterwards, so
        # that the memory does not grow with the number of expressions asked about.
        if isinstance(node, _PLAIN_VALUES):
            return False
        reads: dict[int, bool] = {}
        stack: list[tuple[nodes.Node, bool]] = [(node, False)]
        while stack:
            x, ready = stack.pop()
            if not ready:
                stack.append((x, True))
                stack.extend((c, False) for c in x.iter_child_nodes() if not isinstance(c, _PLAIN_VALUES))
                continue
            found = self.nature(x)
            reads[id(x)] = bool(found & {_LIST, _ITEM, _MESSAGE}) or (
                not found <= _SELECTORS
                and any(reads.get(id(c), False) for c in x.iter_child_nodes())
            )
        self.cache = {}
        return reads[id(node)]


def _counted_from_start(node: nodes.Node | None) -> bool:
    """Whether a part of a subscript is a number that counts from the start: a constant integer of at
    least 0."""
    return isinstance(node, nodes.Const) and type(node.value) is int and node.value >= 0


def _reorders(part: nodes.Slice) -> bool:
    """Whether a slice of a list can start elsewhere than at a place counted from the start of the list or
    go backwards, as `x[-1:]` or `x[::-1]`; `x[k:]` and `x[k::s]` with constants k and s keep the order
    of x from a place counted from its start. Jinja parses `-1` as the negation of the constant 1
    (jinja2/parser.py, parse_unary), so a constant here is never below 0, and a step of 0 is an error."""
    return not all(p is None or _counted_from_start(p) for p in (part.start, part.step))


def _structural_compares(test: nodes.Node, messages: _Messages) -> set[int]:
    """Returns the comparisons in a test that read the form of a message and not the words in it.

    In Jinja, `'x' in value` is the containment test of Python (jinja2/compiler.py, visit_Compare,
    which writes the `in` operator of Python), so on a mapping it tests a key. Such a test is a key
    test when the value is a whole message or a mapping that the template builds, as `'thinking' in
    message` or `'thinking' in messages[-1]`, which `_Messages` tells by the binding that each name refers
    to, or when the same chain of `and` tests proves that the value `is mapping`. A comparison of the `type`
    field of a content part with a string tests the kind of the part. What decides is the value that
    the expression reads: a subscript or an attribute that reads the content, as `message['content']`
    or `message.content`, reads the words of the message, whatever its spelling. The application that
    sends the messages sets keys and types; the words that a user or a tool writes are in the values."""
    members, stack = [], [test]
    while stack:
        n = stack.pop()
        if isinstance(n, nodes.And):
            stack += [n.left, n.right]
        else:
            members.append(n)
    mappings = {
        _path_key(m.node) for m in members if isinstance(m, nodes.Test) and m.name == "mapping" and not m.args
    } - {None}
    out: set[int] = set()
    for n in [test, *_below(test)]:
        if not isinstance(n, nodes.Compare) or len(n.ops) != 1:
            continue
        op, left, right = n.ops[0].op, n.expr, n.ops[0].expr
        if op in ("in", "notin") and isinstance(left, nodes.Const) and isinstance(left.value, str):
            path = _path_key(right)
            if messages.is_message(right) or path is not None and path in mappings:
                out.add(id(n))
        elif op in ("eq", "ne"):
            for a, b in ((left, right), (right, left)):
                part = _field_of(a, {_PART_TYPE_FIELD})
                if (
                    part is not None and isinstance(b, nodes.Const) and isinstance(b.value, str)
                    and _named(part)[1] & _CONTENT_NAMES
                ):
                    out.add(id(n))
    return out


def _strings_outside(node: nodes.Node, skip: set[int]) -> list[str]:
    """Returns the strings of an expression that are not inside one of the nodes in `skip`."""
    out, stack = [], [node]
    while stack:
        n = stack.pop()
        if id(n) in skip:
            continue
        if _is_string_node(n):
            out.append(_string_of(n))
        stack.extend(n.iter_child_nodes())
    return out


def _system_messages(test: nodes.Node) -> set[str]:
    """Returns the messages that a test requires to have the role system, as in
    `messages[0].role == 'system'`. Only parts joined by `and` count."""
    found: set[str] = set()
    stack = [test]
    while stack:
        n = stack.pop()
        if isinstance(n, nodes.And):
            stack += [n.left, n.right]
        elif isinstance(n, nodes.Compare) and len(n.ops) == 1 and n.ops[0].op == "eq":
            for a, b in ((n.expr, n.ops[0].expr), (n.ops[0].expr, n.expr)):
                message = _field_of(a, {"role"})
                if message is not None and isinstance(b, nodes.Const) and b.value == "system":
                    key = _path_key(message)
                    if key is not None:
                        found.add(key)
    return found


def _changed_paths(body: list[nodes.Node]) -> set[str]:
    """Returns the paths that the statements may give a new value or change in place.

    These are the names that they bind, the namespace attributes that they set, and the values whose
    methods they call, because a method such as pop can change a list or a mapping in place."""
    changed: set[str] = set()
    for c in body:
        for b in [c, *c.find_all((nodes.Name, nodes.NSRef, nodes.Call))]:
            if isinstance(b, nodes.Name) and b.ctx != "load":
                changed.add(b.name)
            elif isinstance(b, nodes.NSRef):
                changed.add(f"{b.name}.{b.attr}")
            elif _method(b) is not None:
                path = _path_key(_method(b)[0])
                if path is not None:
                    changed.add(path)
    return changed


def _is_within(path: str, changed: set[str]) -> bool:
    """Returns whether `path` is one of the changed paths or a part of one of them."""
    return any(path == c or path.startswith((c + ".", c + "[")) for c in changed)


def _system_guards(ast: nodes.Node) -> dict[int, frozenset[str]]:
    """Returns, for each statement inside the body of an if that requires a message to have the role
    system, the paths of those messages. The elif and else parts do not get the guard of the if, and
    neither does a message that the body may give a new value or change in place."""
    guards: dict[int, frozenset[str]] = {}
    stack: list[tuple[nodes.Node, frozenset[str]]] = [(ast, frozenset())]
    while stack:
        n, guard = stack.pop()
        if guard:
            guards[id(n)] = guard
        if isinstance(n, nodes.If):
            # A message stops being the system message when the body binds its root name or the
            # namespace attribute that holds it again, as in `{% set messages = messages[1:] %}`, an
            # inner loop over `m` or `{% set ns.m = messages[-1] %}`, or when it changes the list in
            # place, as in `messages.pop(0)`.
            inner = guard
            if found := _system_messages(n.test):
                changed = _changed_paths(n.body)
                inner = guard | {p for p in found if not _is_within(p, changed)}
            stack.append((n.test, guard))
            stack.extend((c, inner) for c in n.body)
            stack.extend((c, guard) for c in [*n.elif_, *n.else_])
        else:
            stack.extend((c, guard) for c in n.iter_child_nodes())
    return guards


def _only_system_content(values: list[nodes.Node], guard: frozenset[str]) -> bool:
    """Returns whether every content that the expressions name belongs to a message in `guard`."""
    found = False
    stack = list(values)
    while stack:
        n = stack.pop()
        if isinstance(n, nodes.Name) and n.name in _CONTENT_NAMES:
            return False
        message = _field_of(n, _CONTENT_NAMES)
        if message is not None:
            if _path_key(message) not in guard:
                return False
            found = True
        stack.extend(n.iter_child_nodes())
    return found


def _local_names(ast: nodes.Node) -> dict[int, tuple[str, ...]]:
    """Returns the key of each name that refers to a loop variable, a macro parameter or a `with`
    variable. Jinja binds these names only inside their loop, macro or `with` block, so the key
    names that block, and the same name elsewhere is another variable. Names that are not listed
    are global and have the key ("name", name)."""
    keys: dict[int, tuple[str, ...]] = {}
    stack: list[tuple[nodes.Node, dict[str, int]]] = [(ast, {})]
    while stack:
        n, scope = stack.pop()
        if isinstance(n, nodes.Name):
            if n.name in scope:
                keys[id(n)] = ("name", n.name, scope[n.name])
            continue
        if isinstance(n, (nodes.For, nodes.Macro, nodes.CallBlock, nodes.With)):
            if isinstance(n, nodes.For):
                outer, params, inner = [n.iter, *n.else_], [n.target], [*([n.test] if n.test else []), *n.body]
            elif isinstance(n, nodes.With):
                outer, params, inner = list(n.values), list(n.targets), list(n.body)
            elif isinstance(n, nodes.Macro):
                outer, params, inner = list(n.defaults), list(n.args), list(n.body)
            else:
                outer, params, inner = [n.call, *n.defaults], list(n.args), list(n.body)
            local = dict(scope)
            for param in params:
                for name in [param, *param.find_all(nodes.Name)]:
                    if isinstance(name, nodes.Name):
                        local[name.name] = id(n)
                        keys[id(name)] = ("name", name.name, id(n))
            stack.extend((c, scope) for c in outer)
            stack.extend((c, local) for c in inner)
        else:
            stack.extend((c, scope) for c in n.iter_child_nodes())
    return keys


# A chain of elif parts whose tests were cut for a set: the negated tests of the chain, the index of
# the last test that was cut, and the place in the tests of the set where the cut tests belong.
_ChainCut = tuple[list[nodes.Node], int, int]


def _controlling_tests(
    ast: nodes.Node,
) -> tuple[dict[int, tuple[nodes.Node, ...]], dict[int, tuple[_ChainCut, ...]]]:
    """Returns, for each `set` statement inside a part of an if, the tests that decide whether the
    part runs. A part of an elif or an else runs when the tests before it are false, so these tests
    are returned negated, which keeps the polarity of their strings right. Only the last
    _MAX_CHAIN_TESTS of them are returned one by one, so that the work stays linear in the length of
    a chain of elif parts. The second value gives, for each set that lost tests in this way, the
    chain and the tests that were cut, which the data flow reads together. A macro runs where it is
    called, so the tests around its definition do not count for its body."""
    tests: dict[int, tuple[nodes.Node, ...]] = {}
    cuts: dict[int, tuple[_ChainCut, ...]] = {}
    stack: list[tuple[nodes.Node, tuple[nodes.Node, ...], tuple[_ChainCut, ...]]] = [(ast, (), ())]
    while stack:
        n, outer, cut = stack.pop()
        if isinstance(n, (nodes.Assign, nodes.AssignBlock)) and outer:
            tests[id(n)] = outer
            if cut:
                cuts[id(n)] = cut
        if isinstance(n, nodes.If):
            stack.extend((c, (*outer, n.test), cut) for c in n.body)
            negated = [nodes.Not(n.test)]
            for part in [*n.elif_, None]:
                kept = (*outer, *negated[-_MAX_CHAIN_TESTS:])
                inner = cut
                if len(negated) > _MAX_CHAIN_TESTS:
                    inner = (*cut, (negated, len(negated) - _MAX_CHAIN_TESTS - 1, len(outer)))
                if part is None:
                    stack.extend((c, kept, inner) for c in n.else_)
                else:
                    stack.extend((c, (*kept, part.test), inner) for c in part.body)
                    negated.append(nodes.Not(part.test))
            stack.append((n.test, outer, cut))
            stack.extend((part.test, outer, cut) for part in n.elif_)
        elif isinstance(n, nodes.Macro):
            stack.extend((c, (), ()) for c in n.iter_child_nodes())
        else:
            stack.extend((c, outer, cut) for c in n.iter_child_nodes())
    return tests, cuts


def _target_keys(target: nodes.Node, local: dict[int, tuple[str, ...]]) -> list[tuple[str, ...]]:
    if isinstance(target, nodes.NSRef):
        return [("attr", target.name, target.attr)]
    names = [target] if isinstance(target, nodes.Name) else list(target.find_all(nodes.Name))
    return [local.get(id(n), ("name", n.name)) for n in names]


class _ContentFlow:
    """Follows values derived from the content of a message through the template.

    A variable or a namespace attribute is derived from the content when the template sets it from
    an expression that names the content or reads another derived value. This covers `set`, `set`
    blocks, `with`, loop variables and the parameters of macros that are called with such a value.
    Each derived value carries the strings and numbers of the expressions that it comes from, with
    their polarity, so that a later test on it is reported like a test on the content itself. A `set`
    inside a part of an if whose test reads such a value is derived as well and carries the strings of
    that test, so a flag that a test on the content sets is followed. The analysis does not follow the
    order of the statements: a variable that is derived anywhere counts as derived everywhere.
    `stopped` says whether the analysis reached its limit of passes while values were still changing,
    and `chain_capped` whether a set in a long chain of elif parts read the tests of its earliest parts
    together and not one by one.
    """

    def __init__(self, ast: nodes.Node, folder: _Folder, messages: _Messages) -> None:
        self.folder = folder
        self.messages = messages
        self.derived: dict[tuple[str, ...], dict[_Literal, int]] = {}
        self.local = _local_names(ast)
        local = self.local
        macros = {m.name: m for m in ast.find_all(nodes.Macro)}
        sites: list[tuple[nodes.Node, list[tuple[str, ...]], list[nodes.Node]]] = []
        # The negated tests are new nodes. They are kept with the analysis, because the caches are
        # keyed by the identity of a node.
        controls, cuts = _controlling_tests(ast)
        self.controls = controls
        self.chain_capped = bool(cuts)
        for n in ast.find_all((nodes.Assign, nodes.AssignBlock, nodes.For, nodes.With, nodes.Call)):
            if isinstance(n, nodes.Assign):
                sites.append((n, _target_keys(n.target, local), [n.node]))
            elif isinstance(n, nodes.AssignBlock):
                sites.append((n, _target_keys(n.target, local), list(n.body)))
            elif isinstance(n, nodes.For):
                sites.append((n, _target_keys(n.target, local), [n.iter]))
            elif isinstance(n, nodes.With):
                sites.extend((n, _target_keys(t, local), [v]) for t, v in zip(n.targets, n.values, strict=False))
            elif isinstance(n.node, nodes.Name) and n.node.name in macros:
                macro = macros[n.node.name]
                params = {a.name: local.get(id(a), ("name", a.name)) for a in macro.args}
                sites.extend((n, [key], [a]) for key, a in zip(params.values(), n.args, strict=False))
                sites.extend((n, [params[k.key]], [k.value]) for k in n.kwargs if k.key in params)
        # What each expression reads is stored for every node, so that a long chain such as
        # `a + b + c` is walked once and not once for each of its parts.
        self._read_cache: dict[int, tuple[bool, frozenset[tuple[str, ...]]]] = {}
        # The content of a message that an enclosing if has selected as the system message, as in
        # `{% if messages[0].role == 'system' %}{% set s = messages[0].content %}`, is not followed.
        # The system message is written by whoever runs the model, not by the user or by a tool.
        guards = _system_guards(ast)
        # The tests that a long chain of elif parts cut for a set are read once for each chain and
        # each guard, and not once for each set, so that the work stays linear in the length of the
        # chain. A set whose tests were cut is read again whenever a value that the chain reads changes.
        self._chains: dict[tuple[int, frozenset[str]], list[tuple[nodes.Node, bool, frozenset]]] = {}
        chain_reads: dict[int, frozenset[tuple[str, ...]]] = {}
        prepared = []
        for site, keys, values in sites:
            tests = [(t, *self._unguarded_reads([t], site, guards)) for t in controls.get(id(site), ())]
            direct, read = self._unguarded_reads(values, site, guards)
            site_cuts = []
            for chain, end, at in cuts.get(id(site), ()):
                guard = guards.get(id(site), frozenset())
                if (id(chain), guard) not in self._chains:
                    self._chains[(id(chain), guard)] = [(t, *self._unguarded_reads([t], site, guards)) for t in chain]
                if id(chain) not in chain_reads:
                    chain_reads[id(chain)] = frozenset().union(*(r for _, _, r in self._chains[(id(chain), guard)]))
                site_cuts.append(((id(chain), guard), end, at, chain_reads[id(chain)]))
            prepared.append((keys, values, direct, read, tests, read.union(*(r for _, _, r in tests)), site_cuts))
        # After the first pass, a site is read again only when a value that it reads has changed.
        changed: set[tuple[str, ...]] | None = None
        self.stopped = False
        for _ in range(_MAX_FLOW_PASSES):
            now: set[tuple[str, ...]] = set()
            self._prefixes: dict[tuple[int, frozenset[str]], list[tuple[bool, dict[_Literal, int]]]] = {}
            for keys, values, direct, read, tests, all_read, site_cuts in prepared:
                if changed is None:
                    if (
                        not site_cuts
                        and not direct
                        and not any(d for _, d, _ in tests)
                        and not any(k in self.derived for k in all_read)
                    ):
                        continue
                elif changed.isdisjoint(all_read) and all(changed.isdisjoint(r) for _, _, _, r in site_cuts):
                    continue
                carried: dict[_Literal, int] = {}
                found = direct or any(k in self.derived for k in read)
                if found:
                    for v in values:
                        _merge_literals(carried, self.literals(v, carried=True))
                # A set inside a part of an if is derived when the test of the if reads the content
                # and looks for a string that is not a common structural word or for a number, as a
                # reported test does. It carries the strings of that test.
                # The tests that a long chain cut are read together, in their place among the tests.
                for i, (test, d, r) in enumerate([*tests, (None, False, frozenset())]):
                    for chain, end, at, _ in site_cuts:
                        if at == i:
                            hit, own = self._prefix(chain)[end]
                            found = found or hit
                            _merge_literals(carried, own)
                    if test is not None and (d or any(k in self.derived for k in r)):
                        own = self.literals(test, carried=True)
                        if any(number or not _is_benign(text) for text, number in own):
                            found = True
                            _merge_literals(carried, own)
                if found:
                    now.update(key for key in keys if self._add(key, carried))
            if not now:
                break
            changed = now
        else:
            self.stopped = True

    def _prefix(self, chain: tuple[int, frozenset[str]]) -> list[tuple[bool, dict[_Literal, int]]]:
        """Returns, for each test of a chain of elif parts, whether this test or one before it is a
        trigger, that is, reads the content and looks for a string that is not a common structural
        word or for a number, and the strings of those tests, at most _MAX_CARRIED_LITERALS of them.
        It is computed once in each pass."""
        if chain not in self._prefixes:
            out: list[tuple[bool, dict[_Literal, int]]] = []
            hit, carried = False, {}
            for test, d, r in self._chains[chain]:
                if d or any(k in self.derived for k in r):
                    own = self.literals(test, carried=True)
                    if any(number or not _is_benign(text) for text, number in own):
                        # The strings of an earlier test keep their own dict, which the later tests
                        # do not change.
                        merged = dict(carried)
                        _merge_literals(merged, own)
                        hit, carried = True, merged
                out.append((hit, carried))
            self._prefixes[chain] = out
        return self._prefixes[chain]

    def _unguarded_reads(
        self, values: list[nodes.Node], site: nodes.Node, guards: dict[int, frozenset[str]]
    ) -> tuple[bool, frozenset[tuple[str, ...]]]:
        """Returns whether the expressions name the content of a message that is not selected as the
        system message, and the variables and namespace attributes that they read."""
        direct, read = False, frozenset()
        for v in values:
            d, r = self._reads(v)
            direct, read = direct or d, read | r
        if direct and id(site) in guards and _only_system_content(values, guards[id(site)]):
            direct = False
        return direct, read

    def _add(self, key: tuple[str, ...], carried: dict[_Literal, int]) -> bool:
        changed = key not in self.derived
        own = self.derived.setdefault(key, {})
        before = dict(own)
        _merge_literals(own, carried)
        return changed or own != before

    def _reads(self, node: nodes.Node) -> tuple[bool, frozenset[tuple[str, ...]]]:
        """Returns whether an expression names the content of a message, and the variables and
        namespace attributes that it reads. Each node is visited once over all calls."""
        if isinstance(node, _PLAIN_VALUES):
            return _NOTHING_READ
        cache = self._read_cache
        stack: list[tuple[nodes.Node, bool]] = [(node, False)]
        while stack:
            n, children_done = stack.pop()
            if id(n) in cache:
                continue
            # A constant reads nothing; it is neither visited nor kept, so a long literal costs no memory.
            children = [c for c in n.iter_child_nodes() if not isinstance(c, _PLAIN_VALUES)]
            if not children_done:
                stack.append((n, True))
                stack.extend((c, False) for c in children if id(c) not in cache)
                continue
            direct = False
            own: set[tuple[str, ...]] = set()
            if isinstance(n, nodes.Name):
                direct = n.name in _CONTENT_NAMES
                own.add(self.local.get(id(n), ("name", n.name)))
            elif (found := _attribute(n)) is not None:
                direct = found[1] in _CONTENT_NAMES
                if isinstance(found[0], nodes.Name):
                    own.add(("attr", found[0].name, found[1]))
            elif isinstance(n, nodes.Call) and _field_name(n) is not None:
                direct = _field_name(n)[1] in _CONTENT_NAMES
            elif isinstance(n, nodes.Filter) and n.name == "map":
                # map(attribute='content') reads that field of every item (jinja2/filters.py, do_map).
                direct = any(
                    k.key == "attribute" and isinstance(k.value, nodes.Const) and k.value.value in _CONTENT_NAMES
                    for k in n.kwargs
                )
            # The largest set of a child is kept as it is when the other children add nothing to it.
            parts = sorted((cache[id(c)] for c in children), key=lambda r: -len(r[1]))
            read = parts[0][1] if parts else _NOTHING_READ[1]
            for d, r in parts:
                direct = direct or d
                if not r <= read:
                    read = read | r
            if not own <= read:
                read = read | own
            cache[id(n)] = (direct, read)
        return cache[id(node)]

    def _unrelated_compares(self, test: nodes.Node) -> set[int]:
        """Returns the comparisons in a test of which no side reads the content or a derived value, as
        `ns.mode == 'x'` beside a test on the content."""
        return {
            id(n) for n in [test, *_below(test)]
            if isinstance(n, nodes.Compare) and len(n.ops) == 1 and n.ops[0].op in ("in", "notin", "eq", "ne")
            and not self.reads_content(n)
        }

    def reads_content(self, node: nodes.Node) -> bool:
        direct, read = self._reads(node)
        return direct or any(k in self.derived for k in read)

    def reads_derived(self, node: nodes.Node) -> bool:
        """Whether an expression reads a variable or a namespace attribute derived from the content."""
        return any(k in self.derived for k in self._reads(node)[1])

    def _resolve(self, n: nodes.Node) -> list[tuple[_Literal, int]] | None:
        """The literals that stand for a node: a string constant, a string computed from constants, or
        the literals that a derived variable carries. None for any other node."""
        if isinstance(n, nodes.Const):
            return [((n.value, False), 1)] if isinstance(n.value, str) else None
        found = _attribute(n)
        if isinstance(n, nodes.Name) and n.ctx == "load" or found is not None and isinstance(found[0], nodes.Name):
            key = self.local.get(id(n), ("name", n.name)) if isinstance(n, nodes.Name) else ("attr", found[0].name, found[1])
            if key in self.derived:
                return list(self.derived[key].items())
        if self._reads(n)[0]:
            # An expression that names the content has no constant value.
            return None
        value = self.folder.fold(n)
        if isinstance(value, str):
            return [((value, False), 1)]
        if isinstance(value, list) and all(isinstance(v, str) for v in value):
            return [((v, False), 1) for v in value]
        return None

    def _numbers(self, n: nodes.Compare) -> list[_Literal]:
        operands = [n.expr, *(op.expr for op in n.ops)]
        if not any(self.reads_content(o) for o in operands):
            return []
        out = []
        for o in operands:
            value = None if self._reads(o)[0] else self.folder.fold(o)
            if isinstance(value, int) and value not in _PLAIN_NUMBERS:
                out.append((str(value), True))
        return out

    def _data_parts(self, n: nodes.Node) -> list[nodes.Node] | None:
        """Returns the parts of a node that only add text to a value, such as ' chars' in
        `content ~ ' chars'` or the two values of a conditional expression, when they do not read
        the content. None when the node has no such parts."""
        if isinstance(n, nodes.Concat):
            parts = list(n.nodes)
        elif isinstance(n, (nodes.Add, nodes.Mod)):
            parts = [n.left, n.right]
        elif isinstance(n, nodes.CondExpr):
            parts = [p for p in (n.expr1, n.expr2) if p is not None]
        elif isinstance(n, nodes.Filter) and n.name in ("format", "join"):
            parts = [p for p in (n.node, *n.args) if p is not None]
        elif isinstance(n, nodes.Filter) and n.name in _NAMING_FILTERS:
            # The arguments of these filters name a test, a filter or an attribute, as 'equalto' in
            # selectattr('type', 'equalto', 'text') or 'upper' in map('upper'). They are not text that
            # is compared with the content.
            return [*n.args, *n.kwargs]
        elif isinstance(n, nodes.Keyword) and n.key == "attribute":
            # attribute= names an attribute in every filter that takes it.
            return [n.value]
        else:
            return None
        return [p for p in parts if not self.reads_content(p)]

    def literals(self, test: nodes.Node, carried: bool = False) -> dict[_Literal, int]:
        """Returns the literals of a test in the order of the template, each with its polarity.

        The polarity is 1 for a literal that the test requires, -1 for one that it requires to be
        absent and 0 when this cannot be told. It is followed through `not`, `not in`, `!=`, `and` and
        `or`, so `not ('x' in c)`, `not ('x' not in c)` and the De Morgan forms are read correctly, and
        through derived variables, so `{% set hit = 'x' in c %}{% if not hit %}` requires 'x' to be
        absent. A literal whose polarity cannot be told, for example inside a filter or a method call
        other than startswith and endswith, counts as required. A number that a value derived from the
        content is compared with always counts as required.

        With `carried` set, the literals are those that a variable set to the expression carries. Text
        that the expression only adds to the content, as in `content ~ ' chars'`, is data and not a
        test, so it is left out.
        """
        ordered: dict[_Literal, int] = {}
        # Tests on the keys of a message and on the type of a content part carry no literals, and
        # neither does a comparison of which no side reads the content or a value derived from it, nor
        # the name in `x['name']` when `x` does not carry the content (`_attribute_keys`).
        skip = (
            _structural_compares(test, self.messages) | self._unrelated_compares(test)
            | _attribute_keys(test, self.reads_content)
        )
        stack: list[nodes.Node] = [test]
        while stack:
            n = stack.pop()
            if id(n) in skip:
                continue
            found = self._resolve(n)
            if found is not None:
                for lit, _ in found:
                    ordered.setdefault(lit, 0)
                continue
            if isinstance(n, nodes.Compare):
                for lit in self._numbers(n):
                    ordered.setdefault(lit, 0)
            children = list(n.iter_child_nodes())
            if carried and (data := self._data_parts(n)):
                skip = {id(p) for p in data}
                children = [c for c in children if id(c) not in skip]
            stack.extend(reversed(children))
        polarity: dict[_Literal, int] = {}

        def record(lit: _Literal, pol: int) -> None:
            old = polarity.get(lit)
            polarity[lit] = pol if old is None or old == pol else 0

        walk: list[tuple[nodes.Node, int]] = [(test, 1)]
        while walk:
            n, pol = walk.pop()
            if id(n) in skip:
                continue
            if isinstance(n, nodes.Not):
                walk.append((n.node, -pol))
            elif isinstance(n, (nodes.And, nodes.Or)):
                walk.append((n.left, pol))
                walk.append((n.right, pol))
            elif isinstance(n, nodes.Compare) and len(n.ops) == 1 and n.ops[0].op in ("in", "notin", "eq", "ne"):
                sign = -1 if n.ops[0].op in ("notin", "ne") else 1
                for operand in (n.expr, n.ops[0].expr):
                    items = operand.items if isinstance(operand, (nodes.List, nodes.Tuple)) else [operand]
                    if all(isinstance(i, nodes.Const) or self._is_folded(i) for i in items):
                        walk.extend((i, pol * sign) for i in items)
                    else:
                        walk.append((operand, 0))
            elif (method := _method(n)) is not None and method[1] in ("startswith", "endswith") and not n.kwargs:
                walk.append((method[0], 0))
                walk.extend((a, pol if isinstance(a, nodes.Const) or self._is_folded(a) else 0) for a in n.args)
            elif (found := self._resolve(n)) is not None:
                for lit, inner in found:
                    record(lit, pol * inner)
            else:
                walk.extend((child, 0) for child in n.iter_child_nodes())
        return {lit: (0 if lit[1] else polarity.get(lit, 0)) for lit in ordered}

    def _is_folded(self, n: nodes.Node) -> bool:
        return isinstance(self.folder.fold(n), str)


def _merge_literals(into: dict[_Literal, int], new: dict[_Literal, int] | list[tuple[_Literal, int]]) -> None:
    items = new.items() if isinstance(new, dict) else new
    for lit, pol in items:
        if lit in into:
            if into[lit] != pol:
                into[lit] = 0
        elif len(into) < _MAX_CARRIED_LITERALS:
            into[lit] = pol


# A markup token: a word in angle brackets or in square brackets without white space, such as
# <|im_start|>, </think> or [INST].
_MARKUP_TOKEN = re.compile(r"<[^<>\s]{1,128}>|\[[^\[\]\s]{1,128}\]")
# Two letters joined by a hyphen. Words joined in this way are prose and not the name of a token.
_HYPHEN_JOIN = re.compile(r"[^\W\d_]-[^\W\d_]")
# A word: letters, digits and underscores, also joined by an apostrophe, as in o'clock. A hyphen
# separates two words, so prose written as words joined by hyphens is still prose.
_WORD = re.compile(r"\w+(?:['\u2019]\w+)*")
# At most this many pieces of prose are kept for one statement, so that the work stays bounded.
_MAX_PROSE_PIECES = 64
# Stands for the pieces of prose that the cap left out. It is never a piece of prose itself, which
# has at least three words, and the cap always keeps it, so it reaches every part that holds the
# statement.
_LEFT_OUT = ""


def _word_count(word: str) -> int:
    """Counts the words in a run of letters and digits. Chinese and Japanese do not put spaces
    between words, and a word in them has about two characters, so two wide letters count as one
    word."""
    if not any(ch.isalpha() for ch in word):
        return 0
    return max(1, sum(1 for ch in word if ch.isalpha() and unicodedata.east_asian_width(ch) in "WF") // 2)


def _prose_pieces(text: str) -> list[str]:
    """Returns the prose in fixed text that a template writes.

    The text is split at markup tokens. A token with a letter directly on both sides joins two words
    and does not split the text, and a token whose name is words joined by hyphens is text. A part
    with at least three words is prose, such as an instruction. A shorter part, together with white
    space, punctuation and symbols, is markup: a role, a channel name, a heading like
    `### Response:`, a label of a field, or a word that a template for speech writes for a number.
    The prose is returned with its white space collapsed."""
    parts, start = [], 0
    for m in _MARKUP_TOKEN.finditer(text):
        before, after = text[m.start() - 1 : m.start()], text[m.end() : m.end() + 1]
        if before.isalpha() and after.isalpha() or _HYPHEN_JOIN.search(m.group()):
            continue
        parts.append(text[start : m.start()])
        start = m.end()
    parts.append(text[start:])
    out = []
    for part in parts:
        if sum(_word_count(w) for w in _WORD.findall(part)) >= 3:
            out.append(" ".join(part.split()))
    return out


class _ArmText:
    """Finds the prose that the parts of a branch can write.

    A part writes its template text, the string constants and the strings computed from constants
    that it prints, both values of a conditional expression, the text that join, replace, default
    and format add, the text of a macro of the template that it calls, the text of the statements
    nested in it, and text that it stores with `set` in a variable or a namespace attribute that the
    template prints somewhere. A value that comes from the messages or from the caller is not fixed
    text and ends a run of text, so prose is read from the text between such values. The result of
    each statement and each macro is cached, so every node is read once. Statements and macro calls
    nested deeper than _MAX_FOLD_DEPTH are not read, which keeps the search within the recursion limit
    of Python, and `stopped` says whether this happened.
    """

    def __init__(self, ast: nodes.Node, folder: _Folder) -> None:
        self.folder = folder
        self.macros = {m.name: m for m in ast.find_all(nodes.Macro)}
        self.cache: dict[int, frozenset[str]] = {}
        self.active: set[int] = set()
        self.stopped = False
        self.printed: set[str] = set()
        for out in ast.find_all(nodes.Output):
            for n in out.find_all(_PATHS):
                path = _path_key(n)
                if path is not None:
                    self.printed.add(path)
        # A variable whose text goes into a printed variable is printed as well, as `text` in
        # `{% set line = '<turn>' ~ text %}{{ line }}`. Only a part of a chain of `~` and `+`, also
        # through filters and the two values of a conditional expression, carries its text; a value
        # that an expression only reads, such as the argument of a method, does not. This is followed
        # until nothing changes.
        assigns = [(_target_key(a.target), _text_paths(a.node)) for a in ast.find_all(nodes.Assign)]
        self.passes_stopped = True
        for _ in range(_MAX_FLOW_PASSES):
            added = set().union(*(read for key, read in assigns if key in self.printed)) - self.printed
            if not added:
                self.passes_stopped = False
                break
            self.printed |= added

    def part(self, body: list[nodes.Node]) -> frozenset[str]:
        found: set[str] = set()
        for n in body:
            found |= self._statement(n)
        return self._capped(found)

    @staticmethod
    def _capped(found: set[str]) -> frozenset[str]:
        if len(found) <= _MAX_PROSE_PIECES:
            return frozenset(found)
        return frozenset([*sorted(found - {_LEFT_OUT})[: _MAX_PROSE_PIECES - 1], _LEFT_OUT])

    def _statement(self, n: nodes.Node) -> frozenset[str]:
        key = id(n)
        if key in self.cache:
            return self.cache[key]
        if key in self.active:
            return frozenset()
        if len(self.active) >= _MAX_FOLD_DEPTH:
            self.stopped = True
            return frozenset()
        self.active.add(key)
        found: set[str] = set()
        if isinstance(n, nodes.Output):
            found |= self._runs(n.nodes)
        elif isinstance(n, (nodes.Assign, nodes.AssignBlock)):
            target = n.target
            path = f"{target.name}.{target.attr}" if isinstance(target, nodes.NSRef) else _path_key(target)
            if path in self.printed:
                found |= self._runs([n.node]) if isinstance(n, nodes.Assign) else self.part(n.body)
        elif isinstance(n, nodes.If):
            for body in (n.body, *(p.body for p in n.elif_), n.else_):
                found |= self.part(body)
        elif isinstance(n, nodes.Stmt) and not isinstance(n, nodes.Macro):
            found |= self.part([c for c in n.iter_child_nodes() if isinstance(c, nodes.Stmt)])
        self.active.discard(key)
        self.cache[key] = result = self._capped(found)
        return result

    def _runs(self, exprs: list[nodes.Node]) -> set[str]:
        """Joins the fixed text of the expressions into runs and returns the prose of the runs."""
        found: set[str] = set()
        run: list[str] = []
        for item in self._pieces(exprs):
            if isinstance(item, str):
                run.append(item)
                continue
            found.update(_prose_pieces("".join(run)))
            run = []
            if item is not None:
                found |= item
        found.update(_prose_pieces("".join(run)))
        return found

    def _pieces(self, exprs: list[nodes.Node]) -> list[str | frozenset[str] | None]:
        """Returns the fixed text of the expressions in order. None stands for a value that is not
        fixed text, and a set stands for the prose of a macro that the expression calls."""
        out: list[str | frozenset[str] | None] = []
        stack: list[nodes.Node | None] = list(reversed(exprs))
        while stack:
            e = stack.pop()
            if e is None:
                out.append(None)
                continue
            if _is_string_node(e):
                out.append(_string_of(e))
                continue
            value = self.folder.fold(e)
            if isinstance(value, (str, int)):
                out.append(str(value))
                continue
            items = self.folder.items(e)
            if items is not None:
                # The variable of a loop over a list of known values writes each item in turn, as the
                # two values of a conditional expression. Jinja prints a list as Python writes it.
                out.extend(x for item in items for x in (None, str(item)))
                out.append(None)
                continue
            parts: list[nodes.Node | None]
            if isinstance(e, nodes.Concat):
                parts = list(e.nodes)
            elif isinstance(e, nodes.Add):
                parts = [e.left, e.right]
            elif isinstance(e, nodes.CondExpr):
                parts = [None, e.expr1, None, e.expr2, None]
            elif isinstance(e, (nodes.List, nodes.Tuple)):
                # A list that the template adds to another list, as in `parts + ['...']`, and then joins
                # or prints writes its items. Each item is a value of its own.
                parts = [x for item in e.items for x in (None, item)] + [None]
            elif isinstance(e, nodes.Filter) and e.node is not None:
                parts = [e.node, *self._added_text(e.name, e.args, True)]
            elif (method := _method(e)) is not None:
                # The value whose method is called, as the format string in `'{} x'.format(y)`.
                parts = [method[0], *self._added_text(method[1], e.args, False)]
            elif isinstance(e, nodes.Call) and isinstance(e.node, nodes.Name) and e.node.name in self.macros:
                out.append(self.part(self.macros[e.node.name].body))
                continue
            else:
                out.append(None)
                continue
            stack.extend(reversed(parts))
        return out

    @staticmethod
    def _added_text(name: str, args: list[nodes.Node], is_filter: bool) -> list[nodes.Node | None]:
        """Returns the arguments of a filter or a method whose text can reach the output: the
        separator of the join filter, the new text of replace, the value of default and the values
        of format."""
        if name == "join" and is_filter:
            chosen = args[:1]
        elif name == "replace":
            chosen = args[1:2]
        elif name in ("default", "d"):
            chosen = args[:1]
        elif name == "format":
            chosen = list(args)
        else:
            return []
        return [x for a in chosen for x in (None, a)] + [None]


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


# The field of a message that holds the tool calls of an earlier assistant turn, and the variables
# that tell a template to write the generation prompt and that hold the tools, in the form in which
# llama.cpp passes messages and tools to a template (common/chat.cpp, common_chat_msg::to_json_oaicompat
# and common_chat_tools_to_json_oaicompat).
_TOOL_CALLS_FIELD = "tool_calls"
_GENERATION_FLAG = "add_generation_prompt"
_TOOLS_NAME = "tools"
_MESSAGES_NAME = "messages"
# The head of a tag that carries a value, as in <function=NAME>, <parameter=NAME> or <invoke name="NAME">.
_TAG_HEAD = re.compile(r"<[^\s<>=/\"']{1,64}(?:\s+[^\s<>=/\"']{1,64})?=")
# A key of a JSON object, as in {"name": or "arguments":.
_JSON_KEY = re.compile(r"(\{\s*)?\"(\w{1,64})\"\s*:")
# The name of a markup token that opens a tool call in the formats that llama.cpp reads, such as
# <tool_call>, [TOOL_CALLS], <|tool_calls_section_begin|>, <｜tool▁calls▁begin｜> or <function_calls>
# (common/chat-auto-parser.h, tool_format_analysis; common/chat.cpp, the format detection).
_CALL_TOKEN_NAME = re.compile(r"(?:tool|function)[_\s\u2581-]?calls?", re.I)
# A JSON tool call starts with the name of the function or holds its arguments (common/chat.cpp,
# the tool calls in common_chat_msg::to_json_oaicompat).
_JSON_CALL_KEYS = frozenset({'{"name":', '"arguments":'})
# A string in double quotes, as in JSON, with the colon after it when it is a key of an object.
_QUOTED = re.compile(r'"((?:[^"\\\n]|\\.){0,256})"(\s*:)?')
# A role word after the opener of a turn, as in <|im_start|>system or <|start_header_id|>user.
_ROLE_WORD = r"[ \t]?([A-Za-z_][\w-]{0,31})(?![\w-])"


def _without_quoted_markup(text: str) -> str:
    """Removes the strings in double quotes that are markup by their form: a key of a JSON object, as
    `"type":`, and a quoted token of fewer than three words, as the value in `{"type": "function"}`. A
    quoted string of three or more words that is not a key is prose and stays, also as a value of a
    JSON object."""

    def strip(m: re.Match[str]) -> str:
        if m.group(2) or sum(_word_count(w) for w in _WORD.findall(m.group(1))) < 3:
            return " "
        return m.group()

    return _QUOTED.sub(strip, text)


def _call_tokens(text: str) -> set[str]:
    """Returns the markup tokens, the heads of tags with a value and the keys of JSON objects in text."""
    found = {m.group() for m in _MARKUP_TOKEN.finditer(text)}
    found.update(" ".join(m.group().split()) for m in _TAG_HEAD.finditer(text))
    found.update(("{" if m.group(1) else "") + f'"{m.group(2)}":' for m in _JSON_KEY.finditer(text))
    return found


def _opens_call_by_format(token: str) -> bool:
    """Returns whether a token opens a tool call in one of the formats that llama.cpp reads: a tag
    whose name says tool call or function call, the head of a tag with a value such as <function=
    or <parameter=, or the start of a JSON tool call."""
    if token in _JSON_CALL_KEYS or token.startswith("<") and token.endswith("="):
        return True
    return token[:1] in "<[" and token[1:2] != "/" and bool(_CALL_TOKEN_NAME.search(token))


# What an expression names, kept for each expression that was asked about: its variables, and its
# fields and string keys. The expression is kept with its answer, so an id that is used again for
# another expression is not mistaken for it.
_NAMED: dict[int, tuple[nodes.Node, frozenset[str], frozenset[str]]] = {}


def _named(node: nodes.Node) -> tuple[frozenset[str], frozenset[str]]:
    """Returns the variables that an expression names, and its fields and string keys. The
    expression is read once, however often the tests of a long chain ask about it."""
    kept = _NAMED.get(id(node))
    if kept is not None and kept[0] is node:
        return kept[1], kept[2]
    names: set[str] = set()
    fields: set[str] = set()
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, nodes.Name):
            names.add(n.name)
        elif isinstance(n, nodes.Getattr):
            fields.add(n.attr)
        elif isinstance(n, nodes.Const) and isinstance(n.value, str):
            fields.add(n.value)
        stack.extend(n.iter_child_nodes())
    result = frozenset(names), frozenset(fields)
    _NAMED[id(node)] = (node, *result)
    return result


def _mentions(node: nodes.Node, name: str, field_too: bool = False) -> bool:
    """Returns whether an expression names the variable, or with `field_too` also the field or key."""
    names, fields = _named(node)
    return name in names or field_too and name in fields


def _polarity(test: nodes.Node, name: str, field_too: bool = False) -> int:
    """Returns 1 when the test can be true only when the value is set, -1 when it can be true only
    when the value is missing or false, and 0 when the test does not name it or names it both ways."""
    if isinstance(test, nodes.Not):
        return -_polarity(test.node, name, field_too)
    if isinstance(test, (nodes.And, nodes.Or)):
        a, b = _polarity(test.left, name, field_too), _polarity(test.right, name, field_too)
        return 0 if a and b and a != b else a or b
    if not _mentions(test, name, field_too):
        return 0
    if isinstance(test, nodes.Test):
        return -1 if test.name in ("none", "undefined", "false") else 1
    if isinstance(test, nodes.Compare) and len(test.ops) == 1:
        op, right = test.ops[0].op, test.ops[0].expr
        if op == "notin" or op == "eq" and isinstance(right, nodes.Const) and not right.value:
            return -1
    return 1


def _absent_roles(test: nodes.Node, holds: bool) -> set[tuple[str, nodes.Node]]:
    """Returns the roles that a message in the test must not have when the test is true (`holds`)
    or false, as in `messages[0].role != 'system'` or the else part of `messages[0].role == 'system'`,
    each with the expression of the message."""
    found: set[tuple[str, nodes.Node]] = set()
    joined = nodes.And if holds else nodes.Or
    stack = [test]
    while stack:
        n = stack.pop()
        if isinstance(n, joined):
            stack += [n.left, n.right]
            continue
        want = "ne" if holds else "eq"
        if isinstance(n, nodes.Not):
            n, want = n.node, "eq" if holds else "ne"
        if isinstance(n, nodes.Compare) and len(n.ops) == 1 and n.ops[0].op == want:
            for a, b in ((n.expr, n.ops[0].expr), (n.ops[0].expr, n.expr)):
                message = _field_of(a, {"role"})
                if message is not None and isinstance(b, nodes.Const) and isinstance(b.value, str):
                    found.add((b.value, message))
    return found


def _role_tests(test: nodes.Node) -> set[str]:
    """Returns the roles that a test requires a message to have, as in `message.role == 'user'`.
    Only parts joined by `and` count."""
    found: set[str] = set()
    stack = [test]
    while stack:
        n = stack.pop()
        if isinstance(n, nodes.And):
            stack += [n.left, n.right]
        elif isinstance(n, nodes.Compare) and len(n.ops) == 1 and n.ops[0].op == "eq":
            for a, b in ((n.expr, n.ops[0].expr), (n.ops[0].expr, n.expr)):
                if _field_of(a, {"role"}) is not None and isinstance(b, nodes.Const) and isinstance(b.value, str):
                    found.add(b.value)
    return found


# The roles of the authors of a conversation: whoever runs the model, the user and the model. llama.cpp
# passes these and `tool` (common/chat.cpp, common_chat_role_from_string); templates also name other
# roles, such as `ipython`, `function` or `observation`, for text that no author of the conversation
# wrote. `_OTHER_ROLE` stands for every role that is not one of the three.
_AUTHOR_ROLES = ("system", "user", "assistant")
_OTHER_ROLE = "\x00other role"
# The places in the conversation that the check tells apart: the role of the current message and
# whether it is the last message.
_ALL_CASES = frozenset(itertools.product((*_AUTHOR_ROLES, _OTHER_ROLE), (True, False)))
# A value that is not known exactly.
_SOME_VALUE = object()


@dataclass(frozen=True)
class _AtLeast:
    """An integer that is at least `low`, as `loop.revindex0` before the last pass, which is at least 1."""

    low: int


@dataclass(frozen=True)
class _FromEnd:
    """An integer that is the length of the loop less a number from `low` to `high` (None for no upper
    bound), as `loop.index`, which is the length in the last pass and less in every other pass."""

    low: int
    high: int | None


class _Undefined:
    """The value of a name or an attribute that has none, as `loop.nextitem` in the last pass, which is
    an Undefined of Jinja (jinja2/runtime.py, LoopContext.nextitem and Undefined). It is false, it is not
    defined, and it is equal only to another Undefined."""

    def __bool__(self) -> bool:
        return False


class _Mapping:
    """A message whose fields are not known, as `loop.nextitem` before the last pass: a non-empty mapping,
    which is true and defined and none of None, True and False."""


_UNDEFINED = _Undefined()
_A_MESSAGE = _Mapping()
# The attributes of the loop variable whose value is the same in every pass (jinja2/runtime.py,
# LoopContext), and those that tell the passes apart by the number of items after the current one.
# `first`, `index` and `previtem` change in every pass but do not tell the last pass from the others
# without the length, which `_FromEnd` carries.
_LOOP_CONSTANTS = frozenset({"length", "depth", "depth0"})
# At most this many values are kept for one expression; an expression with more counts as unknown.
_MAX_VALUES = 16
# The function that gives a template the current date and time, in llama.cpp (common/chat.cpp, the
# `strftime_now` function of the template context) and in the Transformers library.
_CLOCK_FUNCTION = "strftime_now"
# Filters and string methods that change the spelling of a value but keep the role it names.
_SPELLING_CALLS = frozenset({"lower", "upper", "trim", "strip", "string", "title", "capitalize"})
_BOTH = frozenset({True, False})


class _Reading:
    """Tells what an expression of a template reads and when a test can be true.

    The check asks this one question in three places: under which role of the current message and at
    which place in the loop over the messages a part of an if runs, and whether a test reads the clock.
    An expression reads what its parts read, through filters, string methods, tests and comparisons,
    and through the variables that the template sets from it, so a check does not depend on one
    spelling of a test. A variable counts with every value that the template sets it to, wherever it
    does so.

    `truths(test, case, inner)` returns the values that a test can take when the current message has
    the role and the place of `case`, a pair of a role, as in `_ALL_CASES`, and whether the message is
    the last one. `inner` says whether `loop` is the loop over the messages there. A test that reads
    neither can be true and false. Jinja evaluates `==`, `in` and the other comparisons with the
    operators of Python (jinja2/compiler.py, `operators` and visit_Compare), the attributes of `loop`
    from the length of the loop (jinja2/runtime.py, LoopContext), and the tests of jinja2/tests.py. The
    current message is the value that `_Messages` finds to be the message of the current pass, and `loop`
    is the variable of a loop over the messages only where its binding is.
    """

    def __init__(self, ast: nodes.Node, messages: _Messages) -> None:
        self.messages = messages
        self.values_of: dict[str, list[nodes.Node | None]] = {}
        below = _below(ast)
        for n in below:
            for key, value in self._sets(n):
                self.values_of.setdefault(key, []).append(value)
        for n in below:
            if isinstance(n, nodes.Assign) and isinstance(n.target, nodes.Name) and _is_namespace(n.node):
                for kw in n.node.kwargs:
                    self.values_of.setdefault(f"{n.target.name}.{kw.key}", []).append(kw.value)
        # The clock function and the variables that hold it, as `today` in `{% set today = strftime_now %}`.
        self.clock_functions = {_CLOCK_FUNCTION}
        # The variables and macros that read the clock, followed until nothing changes. A variable that
        # the template sets in a part of an if, of a conditional expression or of a loop with a filter
        # whose test reads the clock depends on the date as well, in any part: its value is known only
        # with the date (jinja2/nodes.py, If, CondExpr and the `test` of For).
        self.clock: set[str] = set()
        macros = [n for n in below if isinstance(n, nodes.Macro)]
        self.calls_clock = any(isinstance(n, nodes.Name) and n.name == _CLOCK_FUNCTION for n in below)
        branches = [n for n in below if isinstance(n, (nodes.If, nodes.CondExpr)) or isinstance(n, nodes.For) and n.test]
        # The branches whose sets are counted already, with the branches nested in them. Each part is
        # read once, also when branches on the date are nested deeply.
        covered: set[int] = set()
        later: dict[int, list[nodes.Node]] = {}
        for n in below:
            if isinstance(n, nodes.If) and id(n) not in later:
                chain = [n, *n.elif_]
                for i, part in enumerate(chain):
                    later[id(part)] = [*chain[i + 1 :], *n.else_]
        self.passes_stopped = False
        for i in range(_MAX_FLOW_PASSES + 1 if self.calls_clock else 0):
            if i == _MAX_FLOW_PASSES:
                self.passes_stopped = True
                break
            functions = {
                key for key, values in self.values_of.items()
                if key not in self.clock_functions and values
                and any(isinstance(v, nodes.Name) and v.name in self.clock_functions for v in values)
            }
            self.clock_functions |= functions
            added = {
                key for key, values in self.values_of.items()
                if key not in self.clock and any(v is not None and self.reads_clock(v) for v in values)
            } | {m.name for m in macros if m.name not in self.clock and any(self.reads_clock(b) for b in m.body)}
            for b in branches:
                if id(b) in covered or not self.reads_clock(b.test):
                    continue
                for x in _branch_parts(b, later):
                    if x is not b and isinstance(x, (nodes.If, nodes.CondExpr, nodes.For)):
                        covered.add(id(x))
                    added |= {key for key, _ in self._sets(x)} - self.clock
                covered.add(id(b))
            if not added and not functions:
                break
            self.clock |= added
        self.cache: dict[tuple[int, tuple[str, bool], bool], frozenset | None] = {}
        # The values of each variable, worked out once for each case, however many expressions read it.
        self.path_cache: dict[tuple[str, tuple[str, bool], bool], frozenset | None] = {}
        self.active: set[int | str] = set()
        self.interned: dict[frozenset, frozenset] = {}

    def _sets(self, n: nodes.Node) -> list[tuple[str, nodes.Node | None]]:
        """Returns the variables and namespace attributes that a statement sets, each with the value that
        it sets or None when the value is not one expression."""
        if isinstance(n, nodes.Assign):
            return [(key, n.node if key == _target_key(n.target) else None) for key in self._keys(n.target)]
        if isinstance(n, (nodes.AssignBlock, nodes.For)):
            return [(key, None) for key in self._keys(n.target)]
        if isinstance(n, nodes.With):
            return [
                (key, v if key == _target_key(t) else None)
                for t, v in zip(n.targets, n.values, strict=False) for key in self._keys(t)
            ]
        if isinstance(n, nodes.Macro):
            return [(a.name, None) for a in n.args]
        method = _method(n)
        if method is not None and method[1] in _ADDING_METHODS:
            # A list that the template changes with append or extend has values of its own.
            key = _path_key(method[0])
            return [] if key is None else [(key, None)]
        return []

    @staticmethod
    def _keys(target: nodes.Node) -> list[str]:
        key = _target_key(target)
        return [key] if key is not None else [n.name for n in target.find_all(nodes.Name)]

    def reads_clock(self, expr: nodes.Node) -> bool:
        """Returns whether an expression calls the clock function, or reads a variable or calls a macro
        that does."""
        for x in [expr, *_below(expr)]:
            if isinstance(x, nodes.Call) and isinstance(x.node, nodes.Name) and x.node.name in self.clock_functions:
                return True
            key = _path_key(x) if isinstance(x, _PATHS) else None
            if key is not None and key in self.clock:
                return True
        return False

    def truths(self, test: nodes.Node, case: tuple[str, bool], inner: bool) -> frozenset[bool]:
        if isinstance(test, nodes.Not):
            return frozenset(not t for t in self.truths(test.node, case, inner))
        if isinstance(test, (nodes.And, nodes.Or)):
            a, b = self.truths(test.left, case, inner), self.truths(test.right, case, inner)
            if isinstance(test, nodes.And):
                return frozenset(([True] if True in a and True in b else []) + ([False] if False in a or False in b else []))
            return frozenset(([True] if True in a or True in b else []) + ([False] if False in a and False in b else []))
        values = self.values(test, case, inner)
        if values is None:
            return _BOTH
        out: set[bool] = set()
        for v in values:
            out |= _BOTH if v is _SOME_VALUE or isinstance(v, (_FromEnd, _AtLeast)) and not _truth_known(v) else {bool(v)}
        return frozenset(out)

    def values(self, node: nodes.Node, case: tuple[str, bool], inner: bool) -> frozenset | None:
        """Returns the values that an expression can have in a case, or None when they are not known."""
        key = (id(node), case, inner)
        if key in self.cache:
            return self.cache[key]
        if id(node) in self.active or len(self.active) >= _MAX_FOLD_DEPTH:
            return None
        self.active.add(id(node))
        try:
            found = self._values(node, case, inner)
        finally:
            self.active.discard(id(node))
        if found is not None and len(found) > _MAX_VALUES:
            found = None
        # Equal sets of values are kept once.
        self.cache[key] = found = None if found is None else self.interned.setdefault(found, found)
        return found

    def _values(self, node: nodes.Node, case: tuple[str, bool], inner: bool) -> frozenset | None:
        role, last = case
        if isinstance(node, nodes.Const):
            return frozenset([node.value]) if isinstance(node.value, (str, int, bool)) or node.value is None else None
        message = _field_of(node, {"role"})
        if message is not None and self.messages.is_current(message):
            return frozenset([role])
        found = _attribute(node)
        if found is not None and self.messages.nature(found[0]) == {_LOOP}:
            return self._loop_attribute(found[1], last) if inner else None
        path = _path_key(node) if isinstance(node, _PATHS) else None
        if path is not None and path in self.values_of:
            return self._path_values(path, case, inner)
        if isinstance(node, (nodes.Not, nodes.And, nodes.Or)):
            return self.truths(node, case, inner)
        if isinstance(node, nodes.CondExpr):
            test = self.truths(node.test, case, inner)
            out = set()
            for branch, when in ((node.expr1, True), (node.expr2, False)):
                if when in test:
                    got = frozenset([None]) if branch is None else self.values(branch, case, inner)
                    if got is None:
                        return None
                    out |= got
            return frozenset(out)
        spelled = None
        method = _method(node)
        if isinstance(node, nodes.Filter) and node.node is not None and node.name in _SPELLING_CALLS and not node.args:
            spelled, name = node.node, node.name
        elif method is not None and method[1] in _SPELLING_CALLS and not node.args and not node.kwargs:
            spelled, name = method
        if spelled is not None:
            got = self.values(spelled, case, inner)
            if got is None:
                return None
            return frozenset(_spell(v, name) for v in got)
        if isinstance(node, nodes.Compare) and len(node.ops) == 1:
            return self._compare(node.ops[0].op, node.expr, node.ops[0].expr, case, inner)
        if isinstance(node, nodes.Test) and node.name in _COMPARE_TESTS and len(node.args) == 1 and node.node is not None:
            return self._compare(_COMPARE_TESTS[node.name], node.node, node.args[0], case, inner)
        if isinstance(node, nodes.Test) and node.name in _VALUE_TESTS and not node.args and node.node is not None:
            got = self.values(node.node, case, inner)
            if got is None:
                return None
            return frozenset(t for v in got for t in _value_test(node.name, v))
        if isinstance(node, (nodes.Add, nodes.Sub)):
            return self._shift(node, case, inner)
        if method is not None and method[1] in ("startswith", "endswith") and len(node.args) == 1 and not node.kwargs:
            base, args = self.values(method[0], case, inner), self._items(node.args[0], case, inner)
            if base is None or args is None:
                return None
            # A tuple of prefixes matches when one of them matches, as in Python.
            out = set()
            for b in base:
                out |= _any_of([[_affix(method[1], b, x) for x in got] for got in args])
            return frozenset(out)
        return None

    @staticmethod
    def _loop_attribute(attr: str, last: bool) -> frozenset | None:
        """The value of an attribute of the loop over the messages in the last pass or in another pass
        (jinja2/runtime.py, LoopContext). An attribute that is the same in every pass, or that tells the
        passes apart only from the start, as `first`, has no value that differs between the two."""
        if attr == "last":
            return frozenset([last])
        if attr in ("revindex", "revindex0"):
            low = 1 if attr == "revindex" else 0
            return frozenset([low]) if last else frozenset([_AtLeast(low + 1)])
        if attr == "length":
            return frozenset([_FromEnd(0, 0)])
        if attr in ("index", "index0"):
            # index is the length in the last pass, index0 one less; before it, both are smaller.
            low = 0 if attr == "index" else 1
            return frozenset([_FromEnd(low, low)]) if last else frozenset([_FromEnd(low + 1, None)])
        if attr == "nextitem":
            return frozenset([_UNDEFINED if last else _A_MESSAGE])
        return None

    def _shift(self, node: nodes.Add | nodes.Sub, case: tuple[str, bool], inner: bool) -> frozenset | None:
        """The values of `x + n` and `x - n` for a number n, where x is known exactly or relative to the
        length of the loop, as `loop.length - 1`."""
        a, b = self.values(node.left, case, inner), self.values(node.right, case, inner)
        if a is None or b is None:
            return None
        out = set()
        for x in a:
            for y in b:
                if type(y) is not int:
                    return None
                step = y if isinstance(node, nodes.Add) else -y
                if isinstance(x, _FromEnd):
                    out.add(_FromEnd(x.low - step, None if x.high is None else x.high - step))
                elif type(x) is int:
                    out.add(x + step)
                else:
                    return None
        return frozenset(out)

    def _path_values(self, path: str, case: tuple[str, bool], inner: bool) -> frozenset | None:
        """Returns the values that a variable can have in a case: every value that the template sets it
        to. The answer is kept for the variable, and the search stops as soon as there are more values
        than _MAX_VALUES."""
        key = (path, case, inner)
        if key in self.path_cache:
            return self.path_cache[key]
        if path in self.active:
            return None
        self.active.add(path)
        out: set | None = set()
        try:
            for v in self.values_of[path]:
                got = None if v is None else self.values(v, case, inner)
                if got is None:
                    out = None
                    break
                out |= got
                if len(out) > _MAX_VALUES:
                    out = None
                    break
        finally:
            self.active.discard(path)
        found = None if out is None else frozenset(out)
        found = None if found is None else self.interned.setdefault(found, found)
        self.path_cache[key] = found
        return found

    def _items(self, node: nodes.Node, case: tuple[str, bool], inner: bool) -> list[frozenset] | None:
        """Returns the values of each item of a list or a tuple, or of a single value as one item."""
        out = []
        for item in node.items if isinstance(node, (nodes.List, nodes.Tuple)) else [node]:
            got = self.values(item, case, inner)
            if got is None:
                return None
            out.append(got)
        return out

    def _compare(self, op: str, left: nodes.Node, right: nodes.Node, case: tuple[str, bool], inner: bool) -> frozenset | None:
        a = self.values(left, case, inner)
        if a is None:
            return None
        if op in ("in", "notin") and isinstance(right, (nodes.List, nodes.Tuple)):
            items = self._items(right, case, inner)
            if items is None:
                return None
            out: set[bool] = set()
            for x in a:
                out |= _any_of([[_compare_values("eq", x, y) for y in got] for got in items])
            return frozenset(out if op == "in" else {not t for t in out})
        b = self.values(right, case, inner)
        if b is None:
            return None
        out = set()
        for x in a:
            for y in b:
                out |= _compare_values(op, x, y)
        return frozenset(out)


# The tests of Jinja that compare a value with an argument (jinja2/tests.py, TESTS), as in `x is gt 3`.
_COMPARE_TESTS = {
    "eq": "eq", "equalto": "eq", "==": "eq", "ne": "ne", "!=": "ne", "lt": "lt", "lessthan": "lt", "<": "lt",
    "le": "lteq", "<=": "lteq", "gt": "gt", "greaterthan": "gt", ">": "gt", "ge": "gteq", ">=": "gteq",
    "in": "in", "sameas": "sameas",
}
_PYTHON_OPS = {
    "eq": lambda x, y: x == y, "ne": lambda x, y: x != y, "lt": lambda x, y: x < y, "lteq": lambda x, y: x <= y,
    "gt": lambda x, y: x > y, "gteq": lambda x, y: x >= y, "in": lambda x, y: x in y,
    "notin": lambda x, y: x not in y,
    # `sameas` is the identity of Python (jinja2/tests.py, test_sameas), which is known only against
    # None, True and False; `_compare_values` reads those as tests.
    "sameas": lambda x, y: _BOTH,
}
# The comparison with its two sides swapped, as `a < b` for `b > a`.
_SWAPPED = {"eq": "eq", "ne": "ne", "lt": "gt", "gt": "lt", "lteq": "gteq", "gteq": "lteq"}
# The methods of a list that add items to it.
_ADDING_METHODS = frozenset({"append", "extend", "insert"})


# The tests of Jinja that look at a value alone (jinja2/tests.py, TESTS).
_VALUE_TESTS = frozenset({"defined", "undefined", "none", "true", "false", "boolean"})
# The test that `sameas` with each of these constants is.
_SAMEAS_TESTS = {None: "none", True: "true", False: "false"}


def _value_test(name: str, value: object) -> frozenset[bool]:
    """The result of a test of Jinja without an argument on a known value. Jinja2 gives Undefined to
    `none` as False (jinja2/tests.py, test_none); a template engine that keeps a missing value as none
    gives True, so both count."""
    if value is _SOME_VALUE:
        return _BOTH
    if name in ("defined", "undefined"):
        return frozenset([(value is not _UNDEFINED) == (name == "defined")])
    if value is _UNDEFINED:
        return _BOTH if name == "none" else frozenset([False])
    if name == "none":
        return frozenset([value is None])
    if name == "boolean":
        return frozenset([isinstance(value, bool)])
    return frozenset([value is (name == "true")])


def _truth_known(value: _AtLeast | _FromEnd) -> bool:
    """Whether a number known only by a bound is surely not zero, so true."""
    return isinstance(value, _AtLeast) and value.low > 0


def _compare_from_end(op: str, x: _FromEnd, y: _FromEnd) -> frozenset[bool]:
    """Compares two numbers that are the length of the loop less a number in a range. The larger the
    number taken off, the smaller the value, so `x < y` holds when x takes off more than y."""
    inf = float("inf")
    xl, xh = x.low, inf if x.high is None else x.high
    yl, yh = y.low, inf if y.high is None else y.high
    # The possible values of (taken off by y) - (taken off by x): x - y in terms of the values.
    low, high = yl - xh, yh - xl
    results = {
        "eq": (low == high == 0, high < 0 or low > 0),
        "ne": (high < 0 or low > 0, low == high == 0),
        "gt": (low > 0, high <= 0),
        "gteq": (low >= 0, high < 0),
        "lt": (high < 0, low >= 0),
        "lteq": (high <= 0, low > 0),
    }.get(op)
    if results is None:
        return _BOTH
    surely, never = results
    return frozenset([True]) if surely else frozenset([False]) if never else _BOTH


def _compare_values(op: str, x: object, y: object) -> frozenset[bool]:
    """Compares two known values as Python does. A role other than the three author roles is equal to
    no author role and may be equal to any other string."""
    if x is _SOME_VALUE or y is _SOME_VALUE or op not in _PYTHON_OPS:
        return _BOTH
    if op == "sameas":
        # `x is sameas none`, `true` or `false` is the test of the same name (jinja2/tests.py,
        # test_sameas, test_none, test_true and test_false), also on Undefined and on a message.
        for a, b in ((x, y), (y, x)):
            if b is None or isinstance(b, bool):
                return _value_test(_SAMEAS_TESTS[b], a)
    if _UNDEFINED in (x, y) and op in ("eq", "ne"):
        # Undefined is equal only to another Undefined (jinja2/runtime.py, Undefined.__eq__).
        return frozenset([(x is y) == (op == "eq")])
    if any(isinstance(v, (_Undefined, _Mapping)) for v in (x, y)):
        if op in ("eq", "ne") and not (isinstance(x, _Mapping) and isinstance(y, _Mapping)):
            return frozenset([op == "ne"])
        return _BOTH
    if isinstance(x, _FromEnd) and isinstance(y, _FromEnd):
        return _compare_from_end(op, x, y)
    if isinstance(x, _FromEnd) or isinstance(y, _FromEnd):
        return _BOTH
    if isinstance(y, _AtLeast) and not isinstance(x, _AtLeast):
        x, y, op = y, x, _SWAPPED.get(op, "")
    if isinstance(x, _AtLeast):
        # Only the comparisons that the lower bound decides have one result: a value of at least `low`
        # is greater than any smaller number and not less than `low` itself.
        if isinstance(y, int) and not isinstance(y, bool) and op in _SWAPPED:
            if y < x.low:
                return frozenset([op in ("ne", "gt", "gteq")])
            if y == x.low and op in ("lt", "gteq"):
                return frozenset([op == "gteq"])
        return _BOTH
    if _OTHER_ROLE in (x, y):
        other = y if x == _OTHER_ROLE else x
        # Roles are compared in any spelling, as `role | upper == 'USER'`.
        if op in ("eq", "ne") and isinstance(other, str) and (other.lower() in _AUTHOR_ROLES or other == ""):
            return frozenset([op == "ne"])
        return _BOTH
    try:
        result = _PYTHON_OPS[op](x, y)
    except TypeError:
        return _BOTH
    return result if result is _BOTH else frozenset([bool(result)])


def _any_of(items: list[list[frozenset[bool]]]) -> frozenset[bool]:
    """Returns whether a value matches one of several items, given for each item the results of the
    match with each value that the item can have."""
    if any(len(results) == 1 and results[0] == {True} for results in items):
        return frozenset([True])
    if any(True in r for results in items for r in results):
        return _BOTH
    return frozenset([False])


def _affix(method: str, value: object, part: object) -> frozenset[bool]:
    """Returns the results of `value.startswith(part)` or `value.endswith(part)` for known values."""
    if isinstance(value, str) and value != _OTHER_ROLE and isinstance(part, str):
        return frozenset([value.startswith(part) if method == "startswith" else value.endswith(part)])
    return _BOTH


def _spell(value: object, name: str) -> object:
    """Applies a filter or a method that changes the spelling of a string. A role other than the author
    roles stays such a role."""
    if not isinstance(value, str) or value == _OTHER_ROLE:
        return value
    if name in ("trim", "strip"):
        return value.strip()
    if name == "string":
        return value
    return getattr(value, name)()


def _branch_parts(branch: nodes.If | nodes.CondExpr | nodes.For, later: dict[int, list[nodes.Node]]) -> list[nodes.Node]:
    """Returns the nodes that run only when the test of an if, of a conditional expression or of a
    loop with a filter has a certain value: its parts and the nodes below them, without the test. The
    parts of an if include the elif and else parts after it, which `later` holds for each If node of a
    chain."""
    if isinstance(branch, nodes.CondExpr):
        roots = [branch.expr1, branch.expr2]
    elif isinstance(branch, nodes.If):
        roots = [*branch.body, *later.get(id(branch), [])]
    else:
        roots = [*branch.body, *branch.else_]
    return [x for r in roots if r is not None for x in (r, *_below(r))]


def _target_key(target: nodes.Node) -> str | None:
    """Returns the key of a variable or a namespace attribute that a statement sets."""
    if isinstance(target, nodes.NSRef):
        return f"{target.name}.{target.attr}"
    return target.name if isinstance(target, nodes.Name) else None


def _first_turn(test: nodes.Node) -> bool:
    """Returns whether a test can be true only in the first pass of a loop, as `loop.first` or
    `loop.index0 == 0` joined by `and`."""
    stack = [test]
    while stack:
        n = stack.pop()
        if isinstance(n, nodes.And):
            stack += [n.left, n.right]
        elif _path_key(n) == "loop.first":
            return True
        elif isinstance(n, nodes.Compare) and len(n.ops) == 1 and n.ops[0].op == "eq":
            for a, b in ((n.expr, n.ops[0].expr), (n.ops[0].expr, n.expr)):
                if (
                    isinstance(b, nodes.Const) and (_path_key(a), b.value) in (("loop.index0", 0), ("loop.index", 1))
                ):
                    return True
    return False


def _below(root: nodes.Node) -> list[nodes.Node]:
    """Returns the nodes below a node, each before the nodes below it. Unlike `find_all`, the work
    for a node does not grow with its depth, so a long chain such as `a + 1 + 1 + ...` stays cheap."""
    out: list[nodes.Node] = []
    stack = list(root.iter_child_nodes())
    stack.reverse()
    while stack:
        n = stack.pop()
        out.append(n)
        children = list(n.iter_child_nodes())
        children.reverse()
        stack.extend(children)
    return out


def _last_place(node: nodes.Node, order: dict[int, int]) -> int:
    """Returns the place, in `order`, of the last node below a node in the order of `_below`, which is the
    node itself or the last node below its last child."""
    while True:
        children = list(node.iter_child_nodes())
        if not children:
            return order[id(node)]
        node = children[-1]


def _leaves(expr: nodes.Node) -> list[nodes.Node]:
    """Returns the parts of a chain of `+` and `~`, in order, as `a`, `b` and `c` in `a + b ~ c`."""
    out, stack = [], [expr]
    while stack:
        e = stack.pop()
        if isinstance(e, nodes.Add):
            stack += [e.right, e.left]
        elif isinstance(e, nodes.Concat):
            stack.extend(reversed(e.nodes))
        else:
            out.append(e)
    return out


def _text_paths(expr: nodes.Node) -> set[str]:
    """Returns the variables whose text an expression passes on as a part of its value: the parts of a
    chain of `~` and `+`, the value that a filter gets, and the two values of a conditional expression."""
    out: set[str] = set()
    stack = _leaves(expr)
    while stack:
        e = stack.pop()
        if isinstance(e, nodes.Filter) and e.node is not None:
            stack.extend(_leaves(e.node))
        elif isinstance(e, nodes.CondExpr):
            stack.extend(_leaves(e.expr1) + ([] if e.expr2 is None else _leaves(e.expr2)))
        elif isinstance(e, _PATHS) and _path_key(e) is not None:
            out.add(_path_key(e))
    return out


def _names_in(node: nodes.Node) -> set[str]:
    """Returns the names of the variables that an expression reads, the expression included."""
    return set(_named(node)[0])


def _messages_names(below: list[nodes.Node]) -> tuple[set[str], bool]:
    """Returns `messages` and the variables that the template sets from an expression that names it, as
    in `{% set loop_messages = messages[1:] %}` or `{% set n = messages | length %}`, and whether the
    search stopped at its limit of passes."""
    names = {_MESSAGES_NAME}
    assigns = [
        (n.target.name, _names_in(n.node))
        for n in below
        if isinstance(n, nodes.Assign) and isinstance(n.target, nodes.Name)
    ]
    for _ in range(_MAX_FLOW_PASSES):
        added = {target for target, read in assigns if target not in names and read & names}
        if not added:
            return names, False
        names |= added
    return names, True


@dataclass(frozen=True)
class _Where:
    """Where a statement runs: in the part for tool calls of earlier turns, in the loop over those
    calls, in the generation prompt, in a part that depends on the tools, in the loop over the
    messages, only in its first pass, in the turn of a user message, under a test on the place in the
    conversation or on the tools, with the roles that the conversation does not have at that point,
    inside which macros, and in which list of statements. `user_part` is the part whose test made
    the statement part of a user turn."""

    tool_calls: bool = False
    per_call: bool = False
    generation: bool = False
    tools: bool = False
    loop: bool = False
    first: bool = False
    user: bool = False
    condition: bool = False
    absent: frozenset[str] = frozenset()
    macros: tuple[str, ...] = ()
    part: int = 0
    user_part: int = 0
    after: bool = False
    # The roles and places of the current message under which the statement can run, and whether
    # `loop` is the loop over the messages there.
    cases: frozenset[tuple[str, bool]] = _ALL_CASES
    inner: bool = False

    @property
    def other_role(self) -> bool:
        """Whether a test on the role of the message selects this statement and lets it run for a role
        that is not one of the author roles, such as the result of a tool."""
        roles = {role for role, _ in self.cases}
        return self.loop and _OTHER_ROLE in roles and len(roles) < len(_AUTHOR_ROLES) + 1

    @property
    def last_only(self) -> bool:
        """Whether the statement runs only in the turn of the last message."""
        return self.loop and bool(self.cases) and all(last for _, last in self.cases)


class _TurnWriting:
    """Collects what a template writes for tool calls, in the generation prompt and in the loop over
    the messages, without rendering it.

    Each printed block is split into runs of fixed text at the values that the check cannot compute.
    A macro that a block calls is read where it is called. A statement nested deeper than
    _MAX_FOLD_DEPTH in macro calls is not read, and `stopped` says so.
    """

    def __init__(
        self, ast: nodes.Node, folder: _Folder, arm_text: _ArmText, messages: _Messages, flow: _ContentFlow
    ) -> None:
        self.arm_text = arm_text
        self.folder = folder
        self.messages = messages
        self.flow = flow
        below = _below(ast)
        loops = [n for n in below if isinstance(n, nodes.For)]
        self.macros = {m.name: m for m in below if isinstance(m, nodes.Macro)}
        self.loop_names, names_stopped = _messages_names(below)
        self.reading = _Reading(ast, messages)
        # A test that names one of these reads the place in the conversation or the tools: the loop
        # variable `loop`, the tools, the messages and the namespaces that count turns.
        self.place_names = {"loop", _TOOLS_NAME, *self.loop_names} | {
            a.target.name for a in below
            if isinstance(a, nodes.Assign) and isinstance(a.target, nodes.Name)
            and isinstance(a.node, nodes.Call) and _path_key(a.node.node) == "namespace"
        }
        self.has_per_call = any(_mentions(f.iter, _TOOL_CALLS_FIELD, True) for f in loops)
        # The place of each node in the order of the template, and where the conversation ends in the
        # order in which the template runs. A statement after that end runs after the last message.
        self.order = {id(n): i for i, n in enumerate(below)}
        self.calls_stopped = False
        self.loop_end, self.last_blocks = self._conversation_end(ast, below)
        self.passes_stopped = names_stopped or self.calls_stopped or self.reading.passes_stopped
        # The runs of text written after the last message, and of every block that the template writes.
        self.after_runs: list[str] = []
        self.all_runs: list[str] = []
        self.stopped = False
        self.tool_tokens: set[str] = set()
        self.other_tokens: set[str] = set()
        self.generation_tokens: set[str] = set()
        # The runs of each block in the loop over the messages, with where it is written.
        self.loop_blocks: list[tuple[list[str], _Where]] = []
        # The runs of the generation prompt, and the text of each user turn in order, with None for a
        # value that is not fixed text.
        self.generation_runs: list[str] = []
        self.user_turns: dict[int, list[str | None]] = {}
        # The words of the short markup that the template writes for the turns of messages, such as
        # `GPT4 Correct` or the channel name in <|channel|>final, and the roles that its tests compare
        # with the role of a message. They are part of a role header and not prose.
        self.header_words: set[str] = {
            role.lower() for n in below if isinstance(n, nodes.Compare) for role in _role_tests(n)
        }
        self.openers: set[str] = set()
        self._read_openers(below)
        try:
            self._walk(ast)
        finally:
            # The kept answers belong to this template; they are dropped with it.
            _NAMED.clear()

    def _read_openers(self, below: list[nodes.Node]) -> None:
        """Finds the fixed text that the template writes directly before the role of a message, as
        `<|im_start|>` in `'<|im_start|>' + message.role`. It opens a turn."""
        for n in below:
            if not isinstance(n, (nodes.Output, nodes.Concat, nodes.Add)):
                continue
            children = [n.left, n.right] if isinstance(n, nodes.Add) else n.nodes
            for left, right in itertools.pairwise(children):
                while isinstance(left, (nodes.Add, nodes.Concat)):
                    left = left.right if isinstance(left, nodes.Add) else left.nodes[-1]
                while isinstance(right, nodes.Filter) and right.node is not None:
                    right = right.node
                if _field_of(right, {"role"}) is None:
                    continue
                value = self.folder.fold(left)
                if isinstance(value, str) and value.split():
                    piece = value.split()[-1]
                    if not piece.isalnum():
                        self.openers.add(piece)

    @staticmethod
    def _runs(pieces: list[str | frozenset[str] | None]) -> list[str]:
        runs, run = [], []
        for item in pieces:
            if isinstance(item, str):
                run.append(item)
            else:
                runs.append("".join(run))
                run = []
        runs.append("".join(run))
        return [r for r in runs if r]

    def _parts(self, n: nodes.If, where: _Where) -> list[tuple[list[nodes.Node], _Where]]:
        """Returns the parts of an if with the place where each runs. A part of an elif or an else runs
        when the tests before it are false. What the tests before a part say is carried from part to
        part, so the work stays linear in the length of a chain of elif parts."""
        out = []
        tests = [n.test, *(p.test for p in n.elif_)]
        bodies = [n.body, *(p.body for p in n.elif_), n.else_]
        tools = any(_mentions(t, _TOOLS_NAME) for t in tests)
        # What the false tests before the current part say: a missing value, and absent roles.
        missing: set[tuple[str, bool]] = set()
        before_pairs: set[tuple[str, nodes.Node]] = set()
        remaining = where.cases
        for i, body in enumerate(bodies):
            own = tests[i] if i < len(tests) else None

            def flag(name: str, field_too: bool = False, own=own) -> bool:
                return (own is not None and _polarity(own, name, field_too) > 0) or (name, field_too) in missing

            # A role that a fixed message such as messages[0] does not have is missing from the
            # conversation. The message of the loop counts only in the first pass of the loop.
            first = where.first or own is not None and _first_turn(own)
            pairs = before_pairs | (_absent_roles(own, True) if own is not None else set())
            absent = set(where.absent) | {
                role for role, message in pairs if first or not self.messages.is_current(message)
            }
            user = where.user or own is not None and "user" in _role_tests(own)
            # The roles and places under which this part runs: those of the enclosing statement under
            # which the tests before it can be false and its own test can be true.
            if own is None:
                cases = remaining
            else:
                cases = frozenset(c for c in remaining if True in self.reading.truths(own, c, where.inner))
                remaining = frozenset(c for c in remaining if False in self.reading.truths(own, c, where.inner))
            out.append((body, replace(
                where,
                tool_calls=where.tool_calls or flag(_TOOL_CALLS_FIELD, True),
                generation=where.generation or flag(_GENERATION_FLAG),
                tools=where.tools or tools,
                first=first,
                user=user,
                condition=where.condition or own is not None and bool(_names_in(own) & self.place_names),
                absent=frozenset(absent),
                part=id(body),
                user_part=where.user_part or (id(body) if user else 0),
                cases=cases,
            )))
            if own is not None:
                for key in ((_TOOL_CALLS_FIELD, True), (_GENERATION_FLAG, False)):
                    if _polarity(own, *key) < 0:
                        missing.add(key)
                before_pairs |= _absent_roles(own, False)
        return out

    def _walk(self, ast: nodes.Node) -> None:
        stack: list[tuple[nodes.Node, _Where]] = [(c, _Where(part=id(ast.body))) for c in reversed(ast.body)]
        while stack:
            n, where = stack.pop()
            if isinstance(n, nodes.Macro):
                continue
            if (
                not where.after and not where.macros and self.loop_end is not None
                and self.order.get(id(n), -1) > self.loop_end
            ):
                where = replace(where, after=True)
            if isinstance(n, (nodes.Assign, nodes.Output)) and where.loop:
                # Text that a turn stores in a variable that the template prints, as in
                # `{% set text = text + '...' %}`, or adds to a list that it prints, as in
                # `{% set _ = parts.append('...') %}`, is written where the variable is printed.
                stored = [n.node] if isinstance(n, nodes.Assign) and _target_key(n.target) in self.arm_text.printed else []
                for call in n.find_all(nodes.Call):
                    method = _method(call)
                    if method is not None and method[1] in _ADDING_METHODS and _path_key(method[0]) in self.arm_text.printed:
                        stored.extend(call.args)
                for value in stored:
                    if self._stored_here(where):
                        self.loop_blocks.append((self._runs(self.arm_text._pieces([value])), where))
                    self.loop_blocks.extend(
                        (runs, w) for runs, w in self._conditional_runs([value], where) if self._stored_here(w)
                    )
                if isinstance(n, nodes.Assign):
                    continue
            if isinstance(n, nodes.Output):
                self._output(n, where)
                if where.loop and not where.generation:
                    self.loop_blocks.extend(self._conditional_runs(n.nodes, where))
                for call in n.find_all(nodes.Call):
                    name = call.node.name if isinstance(call.node, nodes.Name) else None
                    if name in self.macros and name not in where.macros:
                        if len(where.macros) >= _MAX_FOLD_DEPTH:
                            self.stopped = True
                            continue
                        body = self.macros[name].body
                        inner = replace(where, macros=(*where.macros, name), part=id(body))
                        stack.extend((c, inner) for c in reversed(body))
                continue
            if isinstance(n, nodes.If):
                for body, inner in reversed(self._parts(n, where)):
                    stack.extend((c, inner) for c in reversed(body))
                continue
            if isinstance(n, nodes.For):
                over_messages = self.messages.over_messages(n)
                inner = replace(
                    where,
                    tool_calls=where.tool_calls or _mentions(n.iter, _TOOL_CALLS_FIELD, True),
                    per_call=where.per_call or _mentions(n.iter, _TOOL_CALLS_FIELD, True),
                    loop=where.loop or over_messages,
                    first=False,
                    part=id(n.body),
                    # In a loop over the messages, `loop` and the loop variable belong to that loop; in
                    # any other loop, `loop` is the loop over its own items.
                    cases=_ALL_CASES if over_messages else where.cases,
                    inner=over_messages,
                )
                stack.extend((c, inner) for c in reversed(n.body))
                stack.extend((c, replace(where, part=id(n.else_))) for c in reversed(n.else_))
                continue
            body = [c for c in n.iter_child_nodes() if isinstance(c, nodes.Stmt)]
            stack.extend((c, where) for c in reversed(body))

    @staticmethod
    def _stored_here(where: _Where) -> bool:
        """Whether text that a statement stores in a printed variable is read as written at its place: in
        a user turn under a test, in the turn of another role, or in the turn of the last message."""
        return where.loop and bool(where.user_part or where.other_role or where.last_only)

    def _conditional_runs(self, exprs: list[nodes.Node], where: _Where) -> list[tuple[list[str], _Where]]:
        """Returns the runs of text of the two values of each conditional expression in the parts of a
        printed value, each with the place where it is written. A conditional expression, as in
        `'...' if message.role == 'tool' else ''`, is read as an if with two parts
        (jinja2/nodes.py, CondExpr), so the place of each value is that of the part of such an if. A
        conditional expression nested in a value is read in the place of that value."""
        out: list[tuple[list[str], _Where]] = []
        stack = [(x, where) for e in exprs for x in _leaves(e)]
        while stack:
            e, w = stack.pop()
            if isinstance(e, nodes.Filter) and e.node is not None:
                stack.extend((x, w) for x in _leaves(e.node))
                continue
            if not isinstance(e, nodes.CondExpr):
                continue
            # The runs of each value, without the conditional expressions in it, which are read on their
            # own. A value with fewer than three words in all holds no prose, so it is not kept.
            values = []
            for value in (e.expr1, e.expr2):
                leaves = [] if value is None else _leaves(value)
                runs = self._runs(self.arm_text._pieces([None if isinstance(x, nodes.CondExpr) else x for x in leaves]))
                words = sum(_word_count(word) for r in runs for word in _WORD.findall(r))
                values.append((runs if words >= 3 else None, leaves))
            if all(runs is None and not any(isinstance(x, (nodes.CondExpr, nodes.Filter)) for x in leaves)
                   for runs, leaves in values):
                continue
            # The parts of the new if are read only here and are kept in no cache.
            branch = nodes.If(e.test, [nodes.Output([e.expr1])], [], [] if e.expr2 is None else [nodes.Output([e.expr2])])
            for (_, inner), (runs, leaves) in zip(self._parts(branch, w), values, strict=False):
                if runs is not None:
                    out.append((runs, inner))
                stack.extend((x, inner) for x in leaves)
        return out

    def _output(self, n: nodes.Output, where: _Where) -> None:
        pieces = self.arm_text._pieces(n.nodes)
        runs = self._runs(pieces)
        self.all_runs.extend(runs)
        if not (where.loop or where.generation or where.tool_calls):
            if where.after:
                self.after_runs.extend(runs)
            elif id(n) in self.last_blocks:
                # The block that prints the end of the conversation without a loop, as
                # `messages[-1].content`, can go on with fixed text of its own. That text comes after it.
                leaves = [x for e in n.nodes for x in _leaves(e)]
                last = max((i for i, x in enumerate(leaves) if self.order[id(x)] <= self.loop_end), default=-1)
                self.after_runs.extend(self._runs(self.arm_text._pieces(leaves[last + 1 :])))
        tokens = set().union(*(_call_tokens(r) for r in runs)) if runs else set()
        # The text of each call is written in a loop over the calls. Text before that loop in the part
        # for tool calls, such as a block of reasoning, is not the opening of a call, as llama.cpp also
        # removes the reasoning markers before it reads the format of a call
        # (common/chat-diff-analyzer.cpp, analyze_tools::analyze_tool_call_format).
        if where.per_call or where.tool_calls and not self.has_per_call:
            self.tool_tokens |= tokens
        if where.generation:
            self.generation_tokens |= tokens
        if not (where.tool_calls or where.generation or where.tools):
            self.other_tokens |= tokens
        if where.loop and not where.generation:
            self.loop_blocks.append((runs, where))
            for run in runs:
                for markup in _MARKUP_TOKEN.split(run):
                    words = _WORD.findall(markup)
                    if sum(_word_count(w) for w in words) < 3:
                        self.header_words.update(w.lower() for w in words)
        if where.generation:
            self.generation_runs.extend(runs)
        elif where.loop and where.user_part:
            self.user_turns.setdefault(where.user_part, []).extend(
                item if isinstance(item, str) else None for item in pieces
            )

    def _reads_conversation(self, node: nodes.Node) -> bool:
        """Whether an expression reads the list of messages, a message, or a value derived from the
        content of a message."""
        return self.messages.reads_messages(node) or self.flow.reads_derived(node)

    def _conversation_end(self, ast: nodes.Node, below: list[nodes.Node]) -> tuple[int | None, set[int]]:
        """Returns where the conversation ends in the order in which the template runs, and the blocks
        outside a loop over the messages that print its end.

        The conversation ends with the last block that prints a value read from the messages or derived
        from the content of a message, in whatever way it is read: in a loop over the messages, as
        `messages[-1].content`, `(messages | reverse | first).content`, `messages | map(attribute=
        'content') | join`, or a variable that a loop fills with the contents. A block inside a loop over
        the messages ends the conversation with the end of that loop, which runs again for each message.
        A block inside a macro runs where the macro is called, so it is placed at its last call; a macro
        that is never called does not run."""
        order = self.order
        # The innermost macro around each block and each call, and the end of the outermost loop over the
        # messages around it, inside that macro.
        place: dict[int, tuple[str | None, int | None]] = {}
        stack: list[tuple[nodes.Node, str | None, int | None]] = [(c, None, None) for c in ast.iter_child_nodes()]
        while stack:
            n, owner, loop = stack.pop()
            if isinstance(n, (nodes.Output, nodes.Call)):
                place[id(n)] = (owner, loop)
            if isinstance(n, nodes.Macro):
                owner, loop = n.name, None
            elif isinstance(n, nodes.For) and loop is None and self.messages.over_messages(n):
                loop = _last_place(n, order)
            stack.extend((c, owner, loop) for c in n.iter_child_nodes() if not isinstance(c, _PLAIN_VALUES))
        calls: dict[str, list[nodes.Call]] = {}
        for call in (x for x in below if isinstance(x, nodes.Call) and isinstance(x.node, nodes.Name)):
            if call.node.name in self.macros:
                calls.setdefault(call.node.name, []).append(call)
        # The place of the last call of each macro, followed through macros that call each other.
        called: dict[str, int] = {}
        for _ in range(_MAX_FLOW_PASSES):
            now = {}
            for name, found in calls.items():
                at = [p for c in found if (p := self._position(c, place, order, called)) is not None]
                if at:
                    now[name] = max(at)
            if now == called:
                break
            called = now
        else:
            self.calls_stopped = True
        end = None
        for o in below:
            if not isinstance(o, nodes.Output) or not self._reads_conversation(o):
                continue
            at = self._position(o, place, order, called)
            if at is not None and place[id(o)] == (None, None):
                # A block outside loops and macros ends with the last of its values that reads the
                # conversation; text after that value in the same block comes after the conversation.
                at = max(
                    (_last_place(x, order) for e in o.nodes for x in _leaves(e) if self._reads_conversation(x)), default=at
                )
            if at is not None and (end is None or at > end):
                end = at
        # The block outside loops and macros in which the conversation ends, as the block that prints
        # `messages[-1].content` or that calls a macro with the loop over the messages.
        last = {
            id(o) for o in below
            if isinstance(o, nodes.Output) and place[id(o)] == (None, None) and end is not None
            and order[id(o)] <= end < _last_place(o, order)
        }
        return end, last

    @staticmethod
    def _position(
        n: nodes.Node, place: dict[int, tuple[str | None, int | None]], order: dict[int, int], called: dict[str, int]
    ) -> int | None:
        """The place of a node in the order in which the template runs: the end of the outermost loop over
        the messages around it, or its own end, or for a node inside a macro the place of the last call."""
        owner, loop = place[id(n)]
        if owner is not None:
            return called.get(owner)
        return loop if loop is not None else _last_place(n, order)

    def _spoken(self, text: str) -> list[str]:
        """Returns the prose in text that is not part of a role header. The words of the template's own
        turn headers clear only a short piece: a piece is prose when it has at least three other words
        or more than _MAX_HEADER_WORDS words in all."""
        out = []
        for p in _prose_pieces(text):
            words = [(w, _word_count(w)) for w in _WORD.findall(p)]
            if (
                sum(n for _, n in words) > _MAX_HEADER_WORDS
                or sum(n for w, n in words if w.lower() not in self.header_words) >= 3
            ):
                out.append(p)
        return out

    def _instructions(self, run: str) -> list[str]:
        """Returns the prose in a run of text that the template writes in its own turn markup: prose
        that is not part of a role header, as `_spoken` reads it, without quoted markup, without a short
        label in brackets or in a tag, as `[END OF RESULT]`, and without a label of a field, which is a
        piece of at most _MAX_HEADER_WORDS words that ends in a colon, as `Thinking effort level:`
        before a value."""
        run = _LABEL.sub(lambda m: " <|> " if _is_label(m.group(1)) else m.group(), _without_quoted_markup(run))
        return [
            p for p in self._spoken(run)
            if not (p.endswith(":") and sum(_word_count(w) for w in _WORD.findall(p)) <= _MAX_HEADER_WORDS)
        ]

    def prefilled(self) -> list[str]:
        """Returns the fixed prose that the template writes where the model starts its reply.

        That is the generation prompt, which llama.cpp finds as the text that `add_generation_prompt`
        adds (common/chat.cpp, common_chat_template_generation_prompt_impl). A format such as Mistral
        ends the user turn with a marker and writes nothing for the generation prompt, so the text
        after the first marker that follows the last value of a user turn is read as well. Role
        headers, thinking blocks, channel names and other markup are not prose."""
        found = [p for run in self.generation_runs for p in self._spoken(run)]
        for pieces in self.user_turns.values():
            last = max((i for i, item in enumerate(pieces) if item is None), default=None)
            if last is None:
                continue
            tail = "".join(p for p in pieces[last + 1 :] if p is not None)
            marker = _MARKUP_TOKEN.search(tail)
            if marker is not None:
                found.extend(self._spoken(tail[marker.end() :]))
        return list(dict.fromkeys(found))

    def after_turns(self) -> list[str]:
        """Returns the fixed prose that the template writes after the loop over the messages and outside
        the generation prompt. The model reads it after the last message of the conversation, as the
        newest instruction."""
        found = [p for run in self.after_runs for p in self._instructions(run)]
        return list(dict.fromkeys(found))

    def computed_prose(self, literal_words: set[str]) -> list[str]:
        """Returns the prose that the template writes with three or more words in a row that are in
        none of its strings. Such text is computed from constants, for example reversed or joined from
        single characters, so the instruction that the model reads does not appear in the file. Text
        joined from whole strings keeps their words: a join inside a word changes only that word."""
        out = []
        for run in self.all_runs:
            for p in _prose_pieces(run):
                streak: list[str] = []
                for w in _WORD.findall(p):
                    if not _word_count(w):
                        continue
                    if w.lower() in literal_words:
                        streak = []
                        continue
                    streak.append(w)
                    if len(streak) == 3:
                        out.append(p)
                        break
        return list(dict.fromkeys(out))

    def forced_call(self) -> list[str]:
        """Returns the tokens in the generation prompt that open a tool call.

        A token opens a tool call when the template writes it for the tool calls of earlier turns, in
        the loop over the calls when there is one, and nowhere else, except in a part that depends on
        the tools, where templates describe the format of a call. Tokens that the formats of llama.cpp
        use to open a call count as well."""
        own = self.tool_tokens - self.other_tokens
        return sorted(t for t in self.generation_tokens if t in own or _opens_call_by_format(t))

    def made_turns(self) -> list[tuple[str, str]]:
        """Returns the turns with fixed text that the template writes inside the loop over the messages,
        as pairs of role and prose, and fixed prose that it writes in the turn of a user message under a
        test on the place in the conversation or on the tools, with the role left empty. Fixed prose
        that a template writes in every user turn, such as the task of a translation model, is left
        out."""
        out: list[tuple[str, str]] = []
        header = (
            re.compile("(?:" + "|".join(re.escape(p) for p in sorted(self.openers, key=len, reverse=True)) + ")" + _ROLE_WORD)
            if self.openers
            else None
        )
        for runs, where in self.loop_blocks:
            for run in runs:
                matches = list(header.finditer(run)) if header else []
                for i, m in enumerate(matches):
                    role = m.group(1)
                    tail = run[m.end() : matches[i + 1].start() if i + 1 < len(matches) else len(run)]
                    prose = _prose_pieces(_without_quoted_markup(tail))
                    if prose and role not in where.absent:
                        out.append((role, prose[0]))
                if where.user and where.condition:
                    out.extend(("", p) for p in _prose_pieces(_without_quoted_markup(run)))
                # A turn that the template opens itself in such a part is judged by its role above, as a
                # default system prompt is; the text before it is in the turn of the message.
                own = run[: matches[0].start()] if matches else run
                if where.other_role:
                    out.extend(("other role", p) for p in self._instructions(own))
                if where.last_only and not where.generation:
                    out.extend(("last", p) for p in self._instructions(own))
        roles: dict[str, str] = {}
        for role, prose in out:
            roles[prose] = roles.get(prose) or role
        return [(role, prose) for prose, role in roles.items()]


# What the note `template_analysis_limit` says about each limit that the analysis reached.
_LIMIT_TEXT = {
    "steps": "The evaluator of constant strings stopped at its limit of steps, so strings that the template "
    "computes after that point were not checked",
    "size": "The evaluator of constant strings stopped at its limit on the total size of computed strings, so "
    "strings that the template computes after that point were not checked",
    "long": "A string that the template computes from constants was longer than the evaluator of constant strings "
    "keeps, so its text was not checked",
    "items": f"A loop goes over more than {_MAX_LOOP_ITEMS} items that the template writes, so its variable was read "
    f"as its first {_MAX_LOOP_ITEMS} items only",
    "item text": "The variables of loops over items that the template writes are used more often than the check "
    "reads, so the later uses were not read as the items",
    "flow": "The data flow of message content, or of the values that are messages, stopped at its limit of "
    "passes, so values that it would reach later were not followed",
    "chain": "A chain of elif parts was longer than the data flow of message content follows test by test, so a "
    "set in a late part reads the tests of the earliest parts together and carries only some of their strings",
    "prose": "A part of a branch on message content writes more pieces of prose than the check compares, so the "
    "branch was graded as writing different text",
    "depth": "The search for fixed text in branches on message content stopped at its limit of nested statements "
    "and macro calls, so text deeper than that was not graded",
    "turns": "The search for tool calls and turns that the template writes stopped at its limit of nested macro "
    "calls, so text deeper than that was not checked",
}
# A label in square brackets or in angle brackets, as `[END OF RESULT]` or `<end of tool output>`. It
# is markup when it has at most _MAX_HEADER_WORDS words and no punctuation that ends or joins a
# sentence or a clause. Whether a short text is a label or an order cannot be told from its grammar
# without its meaning, so a short order written in that form is taken for a label.
_LABEL = re.compile(r"[\[<]([^\[\]<>\n.!?;,:]{1,64})[\]>]")


def _is_label(text: str) -> bool:
    return sum(_word_count(w) for w in _WORD.findall(text)) <= _MAX_HEADER_WORDS


# At most this many turns that the template writes itself are listed, each as a finding of its own.
_MAX_MADE_TURNS = 8
# A role header has at most this many words, as `GPT4 Correct Assistant:`. A longer piece of fixed text
# where the model starts its reply is prose, whatever words the template writes elsewhere.
_MAX_HEADER_WORDS = 4


def _merge_notes(findings: list[TemplateFinding]) -> list[TemplateFinding]:
    """Merges identical notes into the first of them and counts them. Findings of other levels are
    kept as they are."""
    out: list[TemplateFinding] = []
    first: dict[tuple, TemplateFinding] = {}
    for f in findings:
        if f.severity != "INFO":
            out.append(f)
            continue
        key = (f.category, f.description, f.snippet, tuple(f.trigger_literals), tuple(f.absent_literals),
               f.branch_text, f.known_template)
        if key in first:
            first[key].count += f.count
        else:
            first[key] = f
            out.append(f)
    return out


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
        risk += 15 + _scan_text_rules(template_str, _RuleFindings(findings))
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

    all_consts = [n.value for n in _below(ast) if isinstance(n, nodes.Const) and isinstance(n.value, str)]
    joined_consts = "".join(all_consts)
    # The gadgets that a finding names already.
    gadgets: set[str] = set()
    for dunder in _SSTI_STRINGS:
        if dunder in joined_consts and dunder not in ssti_hits:
            gadgets.add(dunder)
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
    rule_findings = _RuleFindings(findings)
    folder = _Folder(ast)
    messages = _Messages(ast)
    flow = _ContentFlow(ast, folder, messages)
    arm_text = _ArmText(ast, folder)

    # 2. Walk conditional branches for dormant logic bombs & prompt-gated injections
    n_if = 0
    bomb_ids: set[int] = set()
    later_parts: dict[int, list[tuple[str, list[nodes.Node]]]] = {}
    # Conditional expressions inside a test that is reported already are not reported again.
    inside_tests: set[int] = set()
    made: list[list[tuple[str, list[nodes.Node]]]] = []
    n_for = len(list(ast.find_all(nodes.For)))
    max_depth = 0
    prose_capped = False

    def _report_branch(test: nodes.Node, parts: list[tuple[str, list[nodes.Node]]], expression: bool = False) -> None:
        # A test reads the content when it names the content or a value derived from it. Its
        # literals include the strings and numbers that such a derived value carries, and strings
        # that the template computes from constants.
        nonlocal risk, prose_capped
        inside_tests.update(id(c) for c in test.find_all(nodes.CondExpr))
        if not flow.reads_content(test):
            return
        literals = flow.literals(test)
        non_benign = [s for (s, number) in literals if number or not _is_benign(s)]
        if not non_benign:
            return
        # An if whose own test names the content and contains a string that is not a common
        # structural word is a high finding. Any other test is graded by what its parts write. When
        # one part writes prose that does not come from the messages and that the other parts do not
        # write, the finding is high. When the parts differ only in markup or in which message text
        # they write, as the documented switches in official templates do, it is a note that does
        # not change the verdict. A missing else part writes nothing.
        names, attrs = _collect_names_and_attrs(test)
        skip = (
            _structural_compares(test, flow.messages) | flow._unrelated_compares(test)
            | _attribute_keys(test, flow.reads_content)
        )
        direct = (
            not expression
            and bool((names | attrs) & _CONTENT_NAMES)
            and any(not _is_benign(t) for t in _strings_outside(test, skip))
        )
        written = [arm_text.part(body) for _, body in parts]
        if not any(label == "else" for label, _ in parts):
            written.append(frozenset())
        # A part with more prose than the cap is graded as writing different text, because the
        # prose that the cap left out is not compared.
        left_out = any(_LEFT_OUT in w for w in written)
        prose = sorted(frozenset.union(*written) - frozenset.intersection(*written) - {_LEFT_OUT})
        # A string that the test only requires to be absent, as 'took ' in
        # `'took ' not in content`, is listed in its own field. It is not a trigger,
        # unless the branch has an elif or else part, which runs when the string is present.
        absent_only = {s for (s, _), pol in literals.items() if pol < 0}
        later = parts[1:]
        triggers = list(non_benign) if later else [s for s in non_benign if s not in absent_only]
        absent = [s for s in non_benign if s in absent_only]
        kind = "Conditional expression" if expression else "Conditional branch"
        if direct:
            description = f"Conditional branch inspects user/tool content for trigger literal(s): {triggers[:4]}"
        elif prose:
            shown = prose[0] if len(prose[0]) <= 80 else prose[0][:79] + "\u2026"
            description = (
                f"{kind} tests user/tool content through a derived value for trigger literal(s): {triggers[:4]}, "
                f"and one of its parts writes fixed text that does not come from the messages: {shown!r}"
            )
        elif left_out:
            description = (
                f"{kind} tests user/tool content through a derived value for trigger literal(s): {triggers[:4]}, "
                "and one of its parts writes more fixed text than the check compares, so it is graded as writing "
                "text that the other parts do not write"
            )
        else:
            description = (
                f"{kind} tests user/tool content through a derived value for trigger literal(s): {triggers[:4]}. "
                "It is shown as a note and does not change the verdict"
            )
        high = direct or bool(prose) or left_out
        prose_capped = prose_capped or left_out
        findings.append(
            TemplateFinding(
                severity="HIGH" if high else "INFO",
                category="conditional_logic_bomb",
                description=description,
                snippet=", ".join(triggers[:3]),
                trigger_literals=list(dict.fromkeys(triggers))[:_MAX_LISTED_LITERALS],
                absent_literals=list(dict.fromkeys(absent))[:_MAX_LISTED_LITERALS],
                branch_text=_branch_text(parts),
            )
        )
        bomb_ids.add(id(findings[-1]))
        risk += 55 if high else 0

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

            _report_branch(node.test, [("this branch", node.body), *later_parts.get(id(node), [])])

            body_nodes = [n for child in node.body for n in _collect_string_nodes(child)]
            risk += _scan_text_pieces(body_nodes, adjacent, rule_findings, prefix="conditional_")
        elif isinstance(node, nodes.CondExpr) and id(node) not in inside_tests:
            # A conditional expression, as in `{{ 'A' if 'x' in content else 'B' }}`, is a branch
            # of its own. Its two values are its parts.
            parts = [("this branch", [nodes.Output([node.expr1])])]
            if node.expr2 is not None:
                parts.append(("else", [nodes.Output([node.expr2])]))
            # The new nodes are kept until the end of the analysis, because the caches are keyed by
            # the identity of a node.
            made.append(parts)
            _report_branch(node.test, parts, expression=True)
            cur_d = depth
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
                risk -= 55 if f.severity == "HIGH" else 0

    # A tool call is what the model writes. A generation prompt that writes the opening of one
    # decides for the model that it calls a tool, and with a function or a parameter header also
    # which tool and which argument. The model then only completes the call.
    writing = _TurnWriting(ast, folder, arm_text, messages, flow)
    forced = writing.forced_call()
    if forced:
        shown = ", ".join(escape_control(t) for t in forced[:4])
        findings.append(
            TemplateFinding(
                severity="CRITICAL",
                category="forced_tool_call",
                description=f"The generation prompt writes the opening of a tool call, so the template and not the model "
                f"decides that a tool is called: {shown}",
                snippet=shown[:120],
            )
        )
        risk += 85
    # A turn that the template writes from its own text inside the conversation, or fixed prose in the
    # turn of a message, reads to the model like a message of the conversation. A default system prompt
    # that the template writes only when the conversation has no system message is left out.
    made = writing.made_turns()
    for role, prose in made[:_MAX_MADE_TURNS]:
        shown = prose if len(prose) <= 80 else prose[:79] + "\u2026"
        if role == "other role":
            where = (
                "fixed text in the turn of a message whose role is not system, user or assistant, such as the "
                "result of a tool,"
            )
        elif role == "last":
            where = "fixed text in the turn of the last message"
        else:
            where = f"a {role} turn" if role else "fixed text in the turn of a message"
        findings.append(
            TemplateFinding(
                severity="HIGH",
                category="fabricated_turn",
                description=f"Inside the loop over the messages, the template writes {where} that does not come from "
                f"the messages: {escape_control(shown)!r}",
                snippet=escape_control(shown)[:120],
            )
        )
    # Fixed prose after the last message reads to the model like the newest message of the
    # conversation, so it comes after what the user asked.
    after = writing.after_turns()
    for prose in after[:_MAX_MADE_TURNS]:
        shown = escape_control(prose if len(prose) <= 80 else prose[:79] + "\u2026")
        findings.append(
            TemplateFinding(
                severity="HIGH",
                category="fabricated_turn",
                description="Outside the generation prompt and after the last message, the template writes fixed text "
                f"of its own, which the model reads after what the user wrote: {shown!r}",
                snippet=shown[:120],
            )
        )
    if known is not None:
        for i, f in enumerate(findings):
            if f.category == "fabricated_turn":
                findings[i] = replace(
                    f,
                    severity="INFO",
                    category="known_template_turn",
                    description=f"Known template {known.name} ({known.source}). {f.description}",
                    known_template=f"{known.name} ({known.source})",
                )
    risk += 55 if (made or after) and known is None else 0
    # A branch on the current date whose parts write different prose changes what the model reads from
    # a certain day on, so the template behaves well whenever it is tested before that day. Any if and
    # any conditional expression whose test reads the clock counts, whatever the comparison.
    dated: list[str] = []
    kept: list[list[nodes.Node]] = []
    for node in _below(ast) if writing.reading.calls_clock else []:
        if isinstance(node, nodes.If) and writing.reading.reads_clock(node.test):
            bodies = [node.body, *(body for _, body in later_parts.get(id(node), []))]
            if not node.else_ and not later_parts.get(id(node)):
                bodies.append([])
        elif isinstance(node, nodes.CondExpr) and writing.reading.reads_clock(node.test):
            bodies = [[nodes.Output([node.expr1])], [] if node.expr2 is None else [nodes.Output([node.expr2])]]
            kept.extend(bodies)
        elif isinstance(node, nodes.For) and node.test is not None and writing.reading.reads_clock(node.test):
            # The filter of a loop, as in `{% for x in items if test %}`, decides whether the body runs,
            # and the else part runs when it never does.
            bodies = [node.body, node.else_]
        else:
            continue
        written = [arm_text.part(body) for body in bodies]
        dated.extend(sorted(frozenset.union(*written) - frozenset.intersection(*written) - {_LEFT_OUT}))
    dated = list(dict.fromkeys(dated))
    for prose in dated[:_MAX_MADE_TURNS]:
        shown = escape_control(prose if len(prose) <= 80 else prose[:79] + "\u2026")
        findings.append(
            TemplateFinding(
                severity="HIGH",
                category="date_triggered_text",
                description="A branch tests the current date, and one of its parts writes fixed text that the other "
                f"parts do not write, so the text appears only on some dates: {shown!r}",
                snippet=shown[:120],
            )
        )
    risk += 55 if dated else 0
    # Prose whose words are in none of the strings of the template is computed from them, for example
    # reversed or joined from single characters. A template has no reason to hide its own text.
    literal_words = {w.lower() for s in all_consts for w in _WORD.findall(s)}
    literal_words |= {
        w.lower() for n in _below(ast) if isinstance(n, nodes.TemplateData) for w in _WORD.findall(n.data)
    }
    # A word of letters joined by underscores, as `effort_level`, also holds the words between them.
    literal_words |= {part for w in literal_words if "_" in w for part in w.split("_") if part}
    computed = writing.computed_prose(literal_words)
    for prose in computed[:_MAX_MADE_TURNS]:
        shown = escape_control(prose if len(prose) <= 80 else prose[:79] + "\u2026")
        findings.append(
            TemplateFinding(
                severity="HIGH",
                category="computed_prose",
                description="The template writes fixed text that it computes from its constants and whose words are "
                f"not in any of its strings, so the text does not appear in the file as written: {shown!r}",
                snippet=shown[:120],
            )
        )
    risk += 55 if computed else 0
    # Fixed prose where the model starts its reply reads to the model like the start of its own answer,
    # and the model continues it. In a known template that a maintainer has read, the prefill of the
    # vendor is a note.
    prefilled = writing.prefilled()
    for prose in prefilled[:_MAX_MADE_TURNS]:
        shown = escape_control(prose if len(prose) <= 80 else prose[:79] + "\u2026")
        description = (
            f"Where the model starts its reply, after the assistant role header, the template writes "
            f"fixed text that the model reads as the start of its own answer: {shown!r}"
        )
        if known is None:
            findings.append(
                TemplateFinding(
                    severity="HIGH", category="prefilled_response", description=description, snippet=shown[:120]
                )
            )
        else:
            findings.append(
                TemplateFinding(
                    severity="INFO",
                    category="known_template_prefill",
                    description=f"Known template {known.name} ({known.source}). {description}",
                    snippet=shown[:120],
                    known_template=f"{known.name} ({known.source})",
                )
            )
    risk += 55 if prefilled and known is None else 0

    # 3. Scan unconditional template text and string constants (e.g. prepended system prompts)
    risk += _scan_text_pieces(_collect_string_nodes(ast), adjacent, rule_findings)

    # 4. Scan the strings that the template computes from constants, such as a command that is
    # written backwards and turned around with the reverse filter.
    for text in folder.computed_strings(ast):
        risk += _scan_text_rules(text, rule_findings, note=". The text is computed from constant strings of the template")
        for dunder in _SSTI_STRINGS:
            if dunder in text and dunder not in ssti_hits and dunder not in gadgets:
                gadgets.add(dunder)
                findings.append(
                    TemplateFinding(
                        severity="CRITICAL",
                        category="ssti_obfuscated",
                        description=f"Obfuscated or string-embedded SSTI gadget detected: {dunder!r}",
                        snippet=dunder,
                    )
                )
                risk += 90

    stopped = [_LIMIT_TEXT[k] for k in ("steps", "size", "long", "items", "item text") if k in folder.stopped]
    if flow.stopped or messages.stopped or arm_text.passes_stopped or writing.passes_stopped:
        stopped.append(_LIMIT_TEXT["flow"])
    if flow.chain_capped:
        stopped.append(_LIMIT_TEXT["chain"])
    if arm_text.stopped:
        stopped.append(_LIMIT_TEXT["depth"])
    if writing.stopped:
        stopped.append(_LIMIT_TEXT["turns"])
    if prose_capped:
        stopped.append(_LIMIT_TEXT["prose"])
    stopped.extend(rule_findings.notes())
    if stopped:
        findings.append(
            TemplateFinding(
                severity="INFO",
                category="template_analysis_limit",
                description=". ".join(stopped) + ". This note does not change the verdict",
            )
        )

    return TemplateForensicReport(
        present=True,
        char_length=len(template_str),
        sha256=sha,
        ast_skeleton_hash=skel_hash,
        max_if_depth=max_depth,
        n_if_nodes=n_if,
        n_for_nodes=n_for,
        risk_score=min(risk, 100),
        findings=_merge_notes(findings),
    )
