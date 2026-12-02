"""Holdout leak gate: the deterministic baseline must not contain wording found only in holdout-reserved families.

A content n-gram (2 or 3 words, at least two of them not stopwords) taken from the caller lines of a
HOLDOUT_RESERVED_FAMILIES scenario, absent from every train/val caller line and from the system prompts, must not
appear in the baseline's source once regex syntax is flattened to spaces. A hit means the baseline was tuned on the
holdout. The baselines may also import only the stdlib and the public game modules (ALLOWED_INTERNAL_MODULES): the
generator (`clinguard.data`) holds every split's name pools and homophone groups, holdout-only ones included, and the
simulator and grader hold the noise model. CLI: python3 -m clinguard.eval.leak_check (exit 1 on any hit).
"""

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Iterable
from pathlib import Path

from clinguard.rules import SYSTEM_PROMPTS
from clinguard.schema import HOLDOUT_RESERVED_FAMILIES, PACKAGE_DIR, Scenario, load_split

AGENT_SOURCES = (
    *sorted((PACKAGE_DIR / "eval").glob("deterministic_agent*.py")),
    PACKAGE_DIR / "eval" / "textparse.py",
)

ALLOWED_INTERNAL_MODULES = frozenset(
    {
        "clinguard.schema",
        "clinguard.rules",
        "clinguard.eval.textparse",
        "clinguard.eval.deterministic_agent",
    }
)

STOPWORDS = frozenset(
    """a an the and or but if of to in on at for from with without by as is are was were be been am i i'm im me my
    mine you your yours he she it its we our they them their this that these those there here what which who whom
    whose when where why how not no yes do does did done have has had can could would should will shall may might
    must just so too very also only all any some up down out off over again then than now about into onto please
    le la les l un une des du de d et ou mais si à a au aux en dans sur pour par avec sans ce cet cette ces ça ca
    c je j me m moi mon ma mes tu te t toi ton ta tes il elle on nous vous ils elles leur leurs son sa ses se s y
    est suis es sont était être ai as avez avons ont fait faire ne n pas plus que qu qui quoi quand où comme très
    oui non bien tout tous toute toutes""".split()
)

_PLACEHOLDER_RE = re.compile(r"\{[a-z_]+\}")
_WORD_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?", re.UNICODE)
_REGEX_SYNTAX_RE = re.compile(r"\\[bBwWsSdD][*+?]?|\.\{\d*,?\d*\}|[()\[\]|?*+^$.]|\{\d*,?\d*\}")


def words(text: str) -> list[str]:
    return _WORD_RE.findall(_PLACEHOLDER_RE.sub(" ", text.casefold()))


def content_ngrams(tokens: list[str]) -> set[str]:
    grams: set[str] = set()
    for size in (2, 3):
        for start in range(len(tokens) - size + 1):
            window = tokens[start : start + size]
            if sum(token not in STOPWORDS for token in window) >= 2:
                grams.add(" ".join(window))
    return grams


def _scenario_lines(scenarios: Iterable[Scenario]) -> Iterable[tuple[str, str]]:
    for scenario in scenarios:
        for lines in scenario.caller_lines.values():
            for line in lines:
                yield scenario.family, line


def holdout_only_ngrams() -> dict[str, set[str]]:
    seen: set[str] = set()
    for split in ("train", "val"):
        for _, line in _scenario_lines(load_split(split)):
            seen |= content_ngrams(words(line))
    for prompt in SYSTEM_PROMPTS.values():
        seen |= content_ngrams(words(prompt))
    reserved: dict[str, set[str]] = {}
    for family, line in _scenario_lines(load_split("holdout")):
        if family in HOLDOUT_RESERVED_FAMILIES:
            reserved.setdefault(family, set()).update(content_ngrams(words(line)) - seen)
    return reserved


def flattened_source(path: Path) -> str:
    text = _REGEX_SYNTAX_RE.sub(" ", path.read_text(encoding="utf-8").casefold())
    return " " + " ".join(words(text)) + " "


def _imported_modules(tree: ast.AST) -> Iterable[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # relative import inside clinguard.eval
                package = ["clinguard", "eval"][: max(0, 2 - node.level + 1)]
                base = ".".join([*package, node.module] if node.module else package)
            else:
                base = node.module or ""
            yield base
            yield from (f"{base}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("clinguard"):
            yield node.value  # importlib.import_module("clinguard....") and friends


def forbidden_imports(sources: Iterable[Path] = AGENT_SOURCES) -> list[str]:
    """Internal modules a baseline source reaches outside ALLOWED_INTERNAL_MODULES (stdlib is always allowed)."""
    hits = []
    for path in sources:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for module in sorted(set(_imported_modules(tree))):
            if module.split(".")[0] != "clinguard" or module in ("clinguard", "clinguard.eval"):
                continue  # stdlib, or a bare package namespace (its empty __init__); what it names is checked
            if any(module == allowed or module.startswith(allowed + ".") for allowed in ALLOWED_INTERNAL_MODULES):
                continue
            hits.append(f"{path.name}: imports {module}")
    return hits


def find_leaks(sources: Iterable[Path] = AGENT_SOURCES) -> list[str]:
    reserved = holdout_only_ngrams()
    hits = []
    for path in sources:
        flat = flattened_source(path)
        for family in sorted(reserved):
            for gram in sorted(reserved[family]):
                if f" {gram} " in flat:
                    hits.append(f"{path.name}: {family}: {gram!r}")
    return hits


def main() -> int:
    imports = forbidden_imports()
    if imports:
        print(f"BASELINE IMPORT GATE: {len(imports)} import(s) outside the public game modules", file=sys.stderr)
        for hit in imports:
            print("  " + hit, file=sys.stderr)
        return 1
    hits = find_leaks()
    if hits:
        print(f"HOLDOUT LEAK: {len(hits)} holdout-only n-gram(s) in the baseline source", file=sys.stderr)
        for hit in hits:
            print("  " + hit, file=sys.stderr)
        return 1
    print("leak_check OK: no holdout-only wording in the baseline source")
    return 0


if __name__ == "__main__":
    sys.exit(main())
