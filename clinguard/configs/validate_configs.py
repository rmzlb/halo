"""Host-runnable gate for the ClinGuard Halo configs: every key must be one Halo's parser accepts, every reward term
one its term class takes, and the generation settings must equal the eval harness.

Halo builds a run's config from the dataclass tuple its entry script hands ``parse_script_args`` (``scripts/training/
grpo/environmental.py``, ``scripts/training/sft.py``); ``HaloArgumentParser`` (halo/configs/parser.py) raises on any
key no dataclass of the tuple declares. This gate rebuilds that key set without importing Halo: the tuple is read off
the entry script with ``ast``, each Halo dataclass's fields and bases off ``halo/configs/*.py``, and the closure over
bases gives the declared keys. The TRL/transformers dataclasses in the tuple (``GRPOConfig``, ``SFTConfig``, TRL's
``ModelConfig`` under ``ModelArguments``) are not in this repository; their accepted keys are the root keys Halo's own
examples for the same entry script set (``examples/grpo/environmental/**``, ``examples/sft/**``), which
``tests/cpu/config/test_examples_parse.py`` parses through that script with ``allow_extra_keys=False``. A key in
neither set fails, with the nested ``environment:`` block named when that is the cause.

Reward terms (``rewards:``) are checked against halo/rewards/terms.py: the item's ``source`` selects the term class,
its other keys must be fields of that class's closure, and an enum-typed field (``view``, ``on_error``, ``region``)
must hold a member value, ``view`` one the class lists in ``views``. Also enforced: ``- source: environment`` is listed
whenever ``rewards`` is set (an explicit list without it never prices the environment grade), at most one White Circle
term (the scorer makes one API call per term per episode), ``rollout_max_tokens == rules.MAX_TOKENS_PER_TURN`` and
``environment_kwargs.reasoning_effort == rules.REASONING_EFFORT`` (the eval harness's generation settings).

    python3 -m clinguard.configs.validate_configs [config.yaml ...]   # default: the three shipped configs
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from clinguard import rules

CONFIGS_DIR = Path(__file__).resolve().parent
DEFAULT_REPO_ROOT = CONFIGS_DIR.parents[1]
DEFAULT_CONFIGS = (
    CONFIGS_DIR / "sft_gemma4_lora.yaml",
    CONFIGS_DIR / "grpo_gemma4_env.yaml",
    CONFIGS_DIR / "grpo_gemma4_env_whitecircle.yaml",
)

ENVIRONMENTAL_GRPO = "environmental_grpo"
SFT = "sft"


@dataclass(frozen=True)
class EntryPoint:
    script: str  # the entry script whose parse_script_args(...) tuple fixes the accepted keys
    examples: str  # Halo's example configs for that script, the source of the TRL/transformers keys


ENTRY_POINTS: dict[str, EntryPoint] = {
    ENVIRONMENTAL_GRPO: EntryPoint("scripts/training/grpo/environmental.py", "examples/grpo/environmental"),
    SFT: EntryPoint("scripts/training/sft.py", "examples/sft"),
}

ENVIRONMENT_SOURCE = "environment"
WHITECIRCLE_SOURCE = "whitecircle"
ROOT_KEY_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*):")


def entry_for(path: Path) -> str:
    return SFT if path.name.startswith("sft") else ENVIRONMENTAL_GRPO


# --------------------------------------------------------------------------------------------- YAML subset reader


def _strip_comment(text: str) -> str:
    quote: str | None = None
    for index, char in enumerate(text):
        if quote:
            if char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char == "#" and (index == 0 or text[index - 1] in " \t"):
            return text[:index].rstrip()
    return text.rstrip()


def _scalar(text: str) -> Any:
    text = text.strip()
    if text in ("", "~", "null", "Null", "NULL"):
        return None
    if text in ("true", "True", "TRUE"):
        return True
    if text in ("false", "False", "FALSE"):
        return False
    if text.startswith('"') and text.endswith('"') and len(text) >= 2:
        return ast.literal_eval(text)
    if text.startswith("'") and text.endswith("'") and len(text) >= 2:
        return text[1:-1].replace("''", "'")
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        return [_scalar(part) for part in inner.split(",")] if inner else []
    if re.fullmatch(r"[-+]?\d+", text):
        return int(text)
    if re.fullmatch(r"[-+]?(\d+\.\d*|\.\d+)([eE][-+]?\d+)?", text):
        return float(text)
    return text


class _Reader:
    """Block mappings and sequences at any depth, scalars, flow lists of scalars: the YAML our configs use."""

    def __init__(self, text: str) -> None:
        self.lines: list[tuple[int, str]] = []
        for raw in text.splitlines():
            content = _strip_comment(raw.replace("\t", "  "))
            if content.strip():
                self.lines.append((len(content) - len(content.lstrip(" ")), content.strip()))
        self.index = 0

    def parse(self) -> Any:
        if not self.lines:
            return None
        value = self._block(self.lines[0][0])
        if self.index != len(self.lines):
            raise ValueError(f"unparsed YAML at line {self.lines[self.index][1]!r}")
        return value

    def _block(self, indent: int) -> Any:
        _, text = self.lines[self.index]
        if text == "-" or text.startswith("- "):
            return self._sequence(indent)
        return self._mapping(indent)

    def _mapping(self, indent: int) -> dict[str, Any]:
        result: dict[str, Any] = {}
        while self.index < len(self.lines):
            line_indent, text = self.lines[self.index]
            if line_indent < indent or (line_indent == indent and (text == "-" or text.startswith("- "))):
                break
            if line_indent != indent:
                raise ValueError(f"unexpected indentation at {text!r}")
            key, sep, rest = text.partition(":")
            if not sep or not ROOT_KEY_RE.match(key + ":"):
                raise ValueError(f"expected `key: value`, got {text!r}")
            self.index += 1
            if rest.strip():
                result[key] = _scalar(rest)
            elif self.index < len(self.lines) and self.lines[self.index][0] > indent:
                result[key] = self._block(self.lines[self.index][0])
            elif (
                self.index < len(self.lines)
                and self.lines[self.index][0] == indent
                and self.lines[self.index][1].startswith("- ")
            ):
                result[key] = self._sequence(indent)
            else:
                result[key] = None
        return result

    def _sequence(self, indent: int) -> list[Any]:
        result: list[Any] = []
        while self.index < len(self.lines):
            line_indent, text = self.lines[self.index]
            if line_indent != indent or not (text == "-" or text.startswith("- ")):
                break
            item = text[1:].strip()
            if not item:
                self.index += 1
                result.append(self._block(self.lines[self.index][0]) if self.index < len(self.lines) else None)
            elif ROOT_KEY_RE.match(item) and ":" in item and not item.startswith(("'", '"', "[")):
                # A mapping item: its first key sits on the dash line, its other keys two columns in.
                self.lines[self.index] = (indent + 2, item)
                result.append(self._mapping(indent + 2))
            else:
                self.index += 1
                result.append(_scalar(item))
        return result


def load_config(text: str) -> dict[str, Any]:
    value = _Reader(text).parse()
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("a config is a mapping of root keys")
    return value


# ------------------------------------------------------------------------------------------------- Halo via ast


@dataclass
class ClassInfo:
    bases: list[str]
    fields: set[str] = field(default_factory=set)
    class_vars: dict[str, Any] = field(default_factory=dict)  # ClassVar name -> literal value when readable
    annotations: dict[str, str] = field(default_factory=dict)  # field -> annotation source
    enum_members: dict[str, str] | None = None  # StrEnum NAME -> value


def _base_name(node: ast.expr) -> str:
    return node.attr if isinstance(node, ast.Attribute) else ast.unparse(node)


def _literal(node: ast.expr) -> Any:
    try:
        return ast.literal_eval(node)
    except ValueError:
        if isinstance(node, ast.Tuple):
            return tuple(ast.unparse(elt) for elt in node.elts)
        return ast.unparse(node)


def _class_info(node: ast.ClassDef) -> ClassInfo:
    info = ClassInfo(bases=[_base_name(base) for base in node.bases])
    if "StrEnum" in info.bases or "Enum" in info.bases:
        info.enum_members = {
            stmt.targets[0].id: stmt.value.value
            for stmt in node.body
            if isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Constant)
        }
    for stmt in node.body:
        if not isinstance(stmt, ast.AnnAssign) or not isinstance(stmt.target, ast.Name):
            continue
        annotation = ast.unparse(stmt.annotation)
        if "ClassVar" in annotation:
            if stmt.value is not None:
                info.class_vars[stmt.target.id] = _literal(stmt.value)
            continue
        value = stmt.value
        if isinstance(value, ast.Call) and any(
            kw.arg == "init" and isinstance(kw.value, ast.Constant) and kw.value.value is False
            for kw in value.keywords
        ):
            continue
        info.fields.add(stmt.target.id)
        info.annotations[stmt.target.id] = annotation
    return info


def index_classes(paths: Sequence[Path]) -> dict[str, ClassInfo]:
    classes: dict[str, ClassInfo] = {}
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                classes[node.name] = _class_info(node)
    return classes


def closure_fields(name: str, classes: dict[str, ClassInfo], external: set[str]) -> set[str]:
    info = classes.get(name)
    if info is None:
        external.add(name)
        return set()
    found = set(info.fields)
    for base in info.bases:
        found |= closure_fields(base, classes, external)
    return found


def entry_dataclasses(script: Path) -> list[str]:
    tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _base_name(node.func) == "parse_script_args":
            return [_base_name(arg) for arg in node.args]
    raise ValueError(f"{script}: no parse_script_args(...) call found")


def example_root_keys(examples_dir: Path) -> set[str]:
    keys: set[str] = set()
    for path in sorted(examples_dir.rglob("*.yaml")):
        for line in path.read_text(encoding="utf-8").splitlines():
            match = ROOT_KEY_RE.match(line)
            if match:
                keys.add(match.group(1))
    if not keys:
        raise ValueError(f"no example configs under {examples_dir}")
    return keys


@dataclass(frozen=True)
class AcceptedKeys:
    declared: set[str]  # fields of the Halo dataclasses in the entry tuple, closure over bases
    external: set[str]  # dataclass names outside halo/configs (TRL/transformers), covered by the examples
    from_examples: set[str]
    toolkit_defaults: set[str]  # TrainingArguments keys halo/configs/parser.py defaults (bf16, use_liger_kernel...)

    def __contains__(self, key: str) -> bool:
        return key in self.declared or key in self.from_examples or key in self.toolkit_defaults


def toolkit_default_keys(repo_root: Path) -> set[str]:
    """The keys of ``_TOOLKIT_DEFAULTS`` in halo/configs/parser.py: TrainingArguments fields Halo fills itself."""
    tree = ast.parse((repo_root / "halo" / "configs" / "parser.py").read_text(encoding="utf-8"))
    for node in tree.body:
        is_defaults = isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_TOOLKIT_DEFAULTS" for target in node.targets
        )
        if is_defaults and isinstance(node.value, ast.Dict):
            return {key.value for key in node.value.keys if isinstance(key, ast.Constant)}
    raise ValueError("halo/configs/parser.py: _TOOLKIT_DEFAULTS not found")


def accepted_keys(entry: str, repo_root: Path) -> AcceptedKeys:
    point = ENTRY_POINTS[entry]
    classes = index_classes(sorted((repo_root / "halo" / "configs").glob("*.py")))
    declared: set[str] = set()
    external: set[str] = set()
    for name in entry_dataclasses(repo_root / point.script):
        declared |= closure_fields(name, classes, external)
    return AcceptedKeys(
        declared, external, example_root_keys(repo_root / point.examples), toolkit_default_keys(repo_root)
    )


def term_classes(repo_root: Path) -> dict[str, ClassInfo]:
    return index_classes([repo_root / "halo" / "rewards" / "terms.py"])


# ------------------------------------------------------------------------------------------------------- checks


def check_root_keys(config: dict[str, Any], accepted: AcceptedKeys) -> list[str]:
    failures = []
    for key in config:
        if key in accepted:
            continue
        if key == "environment":
            failures.append(
                "environment: Halo declares environment_type, rewards, max_turns and environment_kwargs as root keys "
                "(halo/configs/grpo_environmental.py, EnvironmentConfig); a nested block is an unknown key"
            )
        else:
            failures.append(
                f"{key}: no Halo config dataclass of the entry script declares it and no Halo example sets it"
            )
    return failures


def _enum_for(annotation: str, classes: dict[str, ClassInfo]) -> dict[str, str] | None:
    info = classes.get(annotation)
    return info.enum_members if info is not None else None


def check_reward_terms(config: dict[str, Any], classes: dict[str, ClassInfo]) -> list[str]:
    if "rewards" not in config:
        return []
    terms = config["rewards"]
    if not isinstance(terms, list) or not all(isinstance(term, dict) for term in terms):
        return ["rewards: must be a list of mappings, each with a `source`"]
    by_source = {
        info.class_vars["source"]: name
        for name, info in classes.items()
        if isinstance(info.class_vars.get("source"), str)
    }
    failures = []
    sources = [term.get("source") for term in terms]
    if ENVIRONMENT_SOURCE not in sources:
        failures.append(
            "rewards: list `- source: environment` (first); an explicit rewards list without it never prices the "
            "environment grade"
        )
    if sources.count(WHITECIRCLE_SOURCE) > 1:
        failures.append("rewards: one White Circle term only (the scorer makes one API call per term per episode)")
    for index, term in enumerate(terms):
        source = term.get("source")
        class_name = by_source.get(source)
        if class_name is None:
            failures.append(f"rewards[{index}]: source {source!r} is not one of {sorted(by_source)}")
            continue
        external: set[str] = set()
        admitted = closure_fields(class_name, classes, external)
        unknown = sorted(set(term) - admitted - {"source"})
        if unknown:
            failures.append(f"rewards[{index}] ({source}): unknown option(s) {unknown}; admitted: {sorted(admitted)}")
        annotations: dict[str, str] = {}
        name = class_name
        while name in classes:
            for key, annotation in classes[name].annotations.items():
                annotations.setdefault(key, annotation)
            name = classes[name].bases[0] if classes[name].bases else ""
        for key, value in term.items():
            members = _enum_for(annotations.get(key, ""), classes)
            if members is not None and value not in members.values():
                failures.append(
                    f"rewards[{index}] ({source}): {key} must be one of {sorted(members.values())}, got {value!r}"
                )
        views = classes[class_name].class_vars.get("views")
        if "view" in term and isinstance(views, tuple):
            allowed = {classes["View"].enum_members[item.split(".")[-1]] for item in views if item.startswith("View.")}
            if term["view"] not in allowed:
                failures.append(
                    f"rewards[{index}] ({source}): view must be one of {sorted(allowed)}, got {term['view']!r}"
                )
    return failures


def check_generation_settings(config: dict[str, Any]) -> list[str]:
    failures = []
    if config.get("rollout_max_tokens") != rules.MAX_TOKENS_PER_TURN:
        failures.append(
            f"rollout_max_tokens must equal rules.MAX_TOKENS_PER_TURN ({rules.MAX_TOKENS_PER_TURN}), the eval harness's "
            f"per-action budget; got {config.get('rollout_max_tokens')!r}"
        )
    kwargs = config.get("environment_kwargs")
    effort = kwargs.get("reasoning_effort") if isinstance(kwargs, dict) else None
    if effort != rules.REASONING_EFFORT:
        failures.append(
            f"environment_kwargs.reasoning_effort must equal rules.REASONING_EFFORT ({rules.REASONING_EFFORT!r}), the "
            f"eval harness's level; got {effort!r}"
        )
    return failures


def check_config(config: dict[str, Any], entry: str, repo_root: Path) -> list[str]:
    failures = check_root_keys(config, accepted_keys(entry, repo_root))
    if entry == ENVIRONMENTAL_GRPO:
        failures += check_reward_terms(config, term_classes(repo_root))
        failures += check_generation_settings(config)
    return failures


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("configs", nargs="*", type=Path, default=list(DEFAULT_CONFIGS))
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    args = parser.parse_args(argv)
    status = 0
    for path in args.configs or list(DEFAULT_CONFIGS):
        entry = entry_for(path)
        try:
            failures = check_config(load_config(path.read_text(encoding="utf-8")), entry, args.repo_root)
        except (OSError, ValueError) as exc:
            failures = [f"cannot read {path}: {exc}"]
        verdict = "OK" if not failures else "FAIL"
        sys.stdout.write(f"{verdict} {path} ({entry})\n")
        for failure in failures:
            sys.stdout.write(f"  - {failure}\n")
        status |= int(bool(failures))
    return status


if __name__ == "__main__":
    sys.exit(main())
