"""Credential patterns shared by preflight_submission, export_hf_dataset and scrub_trajectories.

Each pattern matches the whole credential, so the same table finds and redacts. A key prefix only counts at a word
start (`risk-...` is not an `sk-` key). A private key matches from its BEGIN line through its END line, headers of an
encrypted key included, or without an END line through its base64 body, newlines raw or JSON-escaped (once or more), so
a key pasted into a log is removed whole. Values of this environment's credential variables (a name ending in TOKEN,
API_KEY, SECRET, PASSWORD or ACCESS_KEY, at least 16 characters) are literal patterns too. A finding is reported by its
label, never by its value. LOCAL_PATH is a home directory path (Linux, macOS, Windows), which no published file
holds. Stdlib only.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable

KEY_BEGIN = r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"
KEY_END = r"-----END (?:[A-Z0-9]+ )*PRIVATE KEY-----"
MAX_KEY_CHARS = 16384  # an 8192-bit RSA key in PEM is about 6.5 KB
PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Hugging Face token", re.compile(r"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{20,}")),
    ("White Circle key", re.compile(r"(?<![A-Za-z0-9])wc-[A-Za-z0-9]{16,}")),
    ("Anthropic key", re.compile(r"(?<![A-Za-z0-9])sk-ant-[A-Za-z0-9_-]{20,}")),
    ("OpenAI-style key", re.compile(r"(?<![A-Za-z0-9])sk-(?!ant-)[A-Za-z0-9_-]{20,}")),
    ("GitHub token", re.compile(r"(?<![A-Za-z0-9])(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})")),
    ("AWS access key", re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![0-9A-Z])")),
    ("Google API key", re.compile(r"(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_-]{35}")),
    ("Google OAuth token", re.compile(r"(?<![A-Za-z0-9])ya29\.[0-9A-Za-z_-]{20,}")),
    ("bearer token", re.compile(r"\b[Bb]earer\s+[A-Za-z0-9._~+/-]{16,}=*")),
    (
        "private key",
        re.compile(rf"{KEY_BEGIN}(?:[\s\S]{{0,{MAX_KEY_CHARS}}}?{KEY_END}|(?:[A-Za-z0-9+/=\s]|\\+[nr])*)"),
    ),
)
LOCAL_PATH = re.compile(r"/home/[a-z_][\w.-]*/|/Users/[A-Za-z][\w.-]*/|\b[A-Za-z]:\\Users\\")
CREDENTIAL_VARIABLE = re.compile(r"(?:TOKEN|API_KEY|SECRET|PASSWORD|ACCESS_KEY)$")
MIN_ENVIRONMENT_VALUE = 16


def literal_patterns(values: Iterable[tuple[str, str]]) -> list[tuple[str, re.Pattern[str]]]:
    """(label, pattern) for each (label, value): the value as written and as escaped inside a JSON string."""
    found = []
    for label, value in sorted(values, key=lambda item: -len(item[1])):
        forms = {value, json.dumps(value, ensure_ascii=False)[1:-1], json.dumps(value)[1:-1]}
        found.append((label, re.compile("|".join(re.escape(form) for form in sorted(forms, key=len, reverse=True)))))
    return found


def credential_values() -> list[tuple[str, re.Pattern[str]]]:
    return literal_patterns(
        (f"value of ${name}", value)
        for name, value in sorted(os.environ.items())
        if CREDENTIAL_VARIABLE.search(name) and len(value) >= MIN_ENVIRONMENT_VALUE
    )


def scan_lines(name: str, lines: Iterable[str], patterns) -> list[str]:
    """``name:line: label`` for every line a pattern matches; the matched text is never returned."""
    return [
        f"{name}:{number}: {label}"
        for number, line in enumerate(lines, 1)
        for label, pattern in patterns
        if pattern.search(line)
    ]
