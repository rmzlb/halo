"""Agent session logs for the trajectory upload: copied, credentials redacted, archived, then checked again.

    python3 -m clinguard.docs.scrub_trajectories --input LABEL=PATH [--input LABEL=PATH ...] --out-tar PATH
        [--deny-list ENV_FILE] [--redact-literal STR ...]

Only the files passed are read. PATH is a log file or a directory whose regular files are all taken; a symbolic link,
a binary or a non UTF-8 file stops the run before anything is written, as does an --out-tar that already exists. Each
file becomes `trajectories/<LABEL>/<path under PATH>`, every match replaced by `[REDACTED:<kind>]`: the credential
patterns of clinguard/docs/secret_patterns.py, the values of this environment's credential variables, every value of
at least 8 characters of the --deny-list file (KEY=VALUE lines, `export` and quotes allowed) and every --redact-literal
string, as written and as escaped inside a JSON string. Files are streamed line by line; the lines of a private key are
joined so that the key goes whole. `trajectories/README.md` indexes the files (session label, path, bytes, lines,
redactions). The archive is reproducible: sorted members, no owner, no time stamp.

A second pass then reads the archive back without the redaction code and searches every line of every member for the
same patterns and values, and for a private key's END line: one finding (member, line and kind, never the value)
removes the archive and exits 1. The archive's exact size is printed, with a warning from MAX_ARCHIVE_BYTES (10 MB, the
limit of a committed file). Stdlib only.
"""

from __future__ import annotations

import argparse
import codecs
import gzip
import io
import re
import sys
import tarfile
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path

from clinguard.docs import secret_patterns

ARCHIVE_ROOT = "trajectories"
MAX_ARCHIVE_BYTES = 10_000_000
MIN_DENY_VALUE = 8
BLOCK = 1 << 20
LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
KEY_BEGIN = re.compile(secret_patterns.KEY_BEGIN)
KEY_END = re.compile(secret_patterns.KEY_END)

Patterns = list[tuple[str, re.Pattern[str]]]


def _not_text(path: Path) -> str | None:
    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(BLOCK), b""):
                if b"\0" in block:
                    return "binary file"
                decoder.decode(block)
        decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        return "not UTF-8 text"
    return None


def _sources(label: str, path: Path) -> tuple[list[tuple[str, Path]], list[str]]:
    if path.is_symlink():
        return [], [f"{label}: {path} is a symbolic link, pass its target"]
    if path.is_file():
        return [(path.name, path)], []
    if not path.is_dir():
        return [], [f"{label}: {path} is not a file or a directory"]
    sources, errors = [], []
    for item in sorted(path.rglob("*")):
        relative = item.relative_to(path).as_posix()
        if item.is_symlink():
            errors.append(f"{label}/{relative}: symbolic link, pass its target as an --input of its own")
        elif item.is_file():
            sources.append((relative, item))
        elif not item.is_dir():
            errors.append(f"{label}/{relative}: not a regular file")
    if not sources and not errors:
        errors.append(f"{label}: no file in {path}")
    return sources, errors


def collect(inputs: Iterable[str]) -> tuple[list[tuple[str, Path]], list[str]]:
    """(name under trajectories/, source) of every file passed, and the reasons to refuse the run."""
    files, errors, labels = [], [], set()
    for item in inputs:
        label, separator, raw = item.partition("=")
        if not separator or not raw or not LABEL.fullmatch(label):
            errors.append(f"--input {item!r}: expected LABEL=PATH, LABEL of letters, digits, '.', '_' or '-'")
            continue
        if label in labels:
            errors.append(f"--input {label}: label given twice")
            continue
        labels.add(label)
        sources, problems = _sources(label, Path(raw).expanduser())
        errors += problems
        for relative, source in sources:
            problem = _not_text(source)
            if problem:
                errors.append(f"{label}/{relative}: {problem}, only text logs are archived")
            else:
                files.append((f"{label}/{relative}", source))
    return files, errors


def deny_values(path: Path) -> list[str]:
    """The values of at least MIN_DENY_VALUE characters of a KEY=VALUE file."""
    values = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        _, separator, value = line.removeprefix("export ").partition("=")
        value = value.strip()
        if value[:1] in ("'", '"') and value.find(value[0], 1) > 0:
            value = value[1 : value.find(value[0], 1)]
        else:
            value = value.split(" #", 1)[0].rstrip()
        if separator and len(value) >= MIN_DENY_VALUE:
            values.append(value)
    return values


def literal_patterns(deny_list: Path | None, literals: Iterable[str]) -> Patterns:
    values = [("deny-list value", value) for value in (deny_values(deny_list) if deny_list else [])]
    values += [("redacted literal", value) for value in literals]
    environment = [("environment credential", pattern) for _, pattern in secret_patterns.credential_values()]
    return [*secret_patterns.literal_patterns(values), *environment]


def _kind(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")


def redact(text: str, literals: Patterns) -> tuple[str, dict[str, int]]:
    """The text with each literal, then each credential pattern, replaced by its marker; the count per kind."""
    counts: dict[str, int] = {}
    for label, pattern in [*literals, *secret_patterns.PATTERNS]:
        kind = _kind(label)
        text, found = pattern.subn(f"[REDACTED:{kind}]", text)
        if found:
            counts[kind] = counts.get(kind, 0) + found
    return text, counts


def _open_key(block: str) -> bool:
    begins = list(KEY_BEGIN.finditer(block))
    if not begins:
        return False
    last = begins[-1]
    return len(block) - last.start() < secret_patterns.MAX_KEY_CHARS and not KEY_END.search(block, last.end())


def records(lines: Iterable[str]) -> Iterator[str]:
    """The lines, except that the lines of a private key come as one record, so that redact removes the key whole."""
    block = ""
    for line in lines:
        block += line
        if not _open_key(block):
            yield block
            block = ""
    if block:
        yield block


def scrub_file(source: Path, target: Path, literals: Patterns) -> dict[str, int]:
    counts: dict[str, int] = {}
    target.parent.mkdir(parents=True, exist_ok=True)
    with (
        source.open(encoding="utf-8", newline="\n") as handle,
        target.open("w", encoding="utf-8", newline="") as out,
    ):
        for record in records(handle):
            text, found = redact(record, literals)
            out.write(text)
            for kind, count in found.items():
                counts[kind] = counts.get(kind, 0) + count
    return counts


def _line_count(path: Path) -> int:
    count, last = 0, b"\n"
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(BLOCK), b""):
            count += block.count(b"\n")
            last = block[-1:]
    return count + int(last != b"\n")


def index(rows: list[tuple[str, int, int, dict[str, int]]]) -> str:
    lines = [
        "# Agent trajectories",
        "",
        "Agent session logs, one directory per session label. Credentials, the values of a deny list and literal "
        "strings are replaced by `[REDACTED:<kind>]`; the archive was searched for them again once written.",
        "",
        "| session | file | bytes | lines | redactions |",
        "|---|---|---|---|---|",
    ]
    for name, size, count, counts in rows:
        kinds = ", ".join(f"{kind} {found}" for kind, found in sorted(counts.items())) or "0"
        lines.append(f"| {name.partition('/')[0]} | `{name}` | {size} | {count} | {kinds} |")
    return "\n".join(lines) + "\n"


def write_archive(staging: Path, out_tar: Path) -> None:
    with (
        out_tar.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as tar,
    ):
        for path in sorted(p for p in staging.rglob("*") if p.is_file()):
            info = tarfile.TarInfo(path.relative_to(staging).as_posix())
            info.size, info.mode = path.stat().st_size, 0o644
            with path.open("rb") as handle:
                tar.addfile(info, handle)


def verify(archive: Path, literals: Patterns) -> list[str]:
    """Every line of every member searched again, apart from redact: ``member:line: kind`` per credential left."""
    patterns = [*secret_patterns.PATTERNS, *literals, ("private key END line", KEY_END)]
    findings = []
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            parts = member.name.split("/")
            if not member.isfile() or parts[0] != ARCHIVE_ROOT or ".." in parts or len(parts) < 2:
                findings.append(f"{member.name}: unexpected archive member")
                continue
            with io.TextIOWrapper(tar.extractfile(member), encoding="utf-8", errors="replace", newline="\n") as lines:
                findings += secret_patterns.scan_lines(member.name, lines, patterns)
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", action="append", required=True, metavar="LABEL=PATH", help="a log file or folder")
    parser.add_argument("--out-tar", type=Path, required=True, help="the .tar.gz to create")
    parser.add_argument("--deny-list", type=Path, metavar="ENV_FILE", help="KEY=VALUE file whose values are redacted")
    parser.add_argument("--redact-literal", action="extend", nargs="+", default=[], metavar="STR")
    args = parser.parse_args(argv)
    out_tar = args.out_tar.expanduser().resolve()
    errors = []
    if out_tar.exists():
        errors.append(f"--out-tar {out_tar} exists")
    if args.deny_list and not args.deny_list.is_file():
        errors.append(f"--deny-list {args.deny_list} is not a file")
    if "" in args.redact_literal:
        errors.append("--redact-literal: an empty string would match everywhere")
    files, problems = collect(args.input)
    errors += problems
    if errors:
        print("nothing archived:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 2
    literals = literal_patterns(args.deny_list, args.redact_literal)
    with tempfile.TemporaryDirectory(prefix="clinguard-scrub-") as tmp:
        staging = Path(tmp)
        rows = []
        for name, source in files:
            target = staging / ARCHIVE_ROOT / name
            counts = scrub_file(source, target, literals)
            rows.append((name, target.stat().st_size, _line_count(target), counts))
            found = ", ".join(f"{kind} {count}" for kind, count in sorted(counts.items())) or "nothing redacted"
            print(f"{ARCHIVE_ROOT}/{name}: {found}")
        (staging / ARCHIVE_ROOT / "README.md").write_text(index(rows), encoding="utf-8")
        out_tar.parent.mkdir(parents=True, exist_ok=True)
        try:
            write_archive(staging, out_tar)
        except BaseException:
            out_tar.unlink(missing_ok=True)
            raise
    findings = verify(out_tar, literals)
    if findings:
        out_tar.unlink()
        print("archive check failed, archive removed:\n  " + "\n  ".join(findings), file=sys.stderr)
        return 1
    size = out_tar.stat().st_size
    print(f"archive ready: {out_tar}, {size} bytes, {len(files)} files, checked again")
    if size >= MAX_ARCHIVE_BYTES:
        print(
            f"warning: {size} bytes, at or over the {MAX_ARCHIVE_BYTES} byte limit; pass fewer sessions",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
