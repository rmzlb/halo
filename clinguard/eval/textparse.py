"""Language facts shared by the simulator, the grader and the deterministic agent: month names, digit words,
date and clock-time extraction in EN/FR. No grading lexicon lives here."""

from __future__ import annotations

import re
import unicodedata
from datetime import date

MONTHS_EN = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]
MONTHS_FR = [
    "janvier",
    "février",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "août",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
]
_MONTH_ALIASES: dict[str, int] = {}
for _i, _name in enumerate(MONTHS_EN, start=1):
    _MONTH_ALIASES[_name] = _i
    _MONTH_ALIASES[_name[:3]] = _i
_MONTH_ALIASES["sept"] = 9
for _i, _name in enumerate(MONTHS_FR, start=1):
    _MONTH_ALIASES[_name] = _i
for _alias, _num in {
    "janv": 1,
    "fevrier": 2,
    "févr": 2,
    "fevr": 2,
    "avr": 4,
    "juil": 7,
    "aout": 8,
    "sep": 9,
    "decembre": 12,
    "déc": 12,
    "dec": 12,
}.items():
    _MONTH_ALIASES[_alias] = _num

DIGIT_WORDS: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "zéro": "0",
    "un": "1",
    "deux": "2",
    "trois": "3",
    "quatre": "4",
    "cinq": "5",
    "sept": "7",
    "huit": "8",
    "neuf": "9",
}
_DIGIT_WORD_RE = re.compile(
    r"\b("
    + "|".join(sorted(DIGIT_WORDS, key=len, reverse=True))
    + r")\b(?:[\s\-]+\b("
    + "|".join(sorted(DIGIT_WORDS, key=len, reverse=True))
    + r")\b)+",
    re.IGNORECASE,
)
_MONTH_RE = "(?:" + "|".join(sorted(_MONTH_ALIASES, key=len, reverse=True)) + r")\.?"
_ORD = r"(?:st|nd|rd|th|er|e|ème)?"
_DATE_PATTERNS = [
    ("iso", re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")),
    ("numeric", re.compile(r"\b(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})\b")),
    (
        "dmy",
        re.compile(
            r"\b(\d{1,2})" + _ORD + r"\s*,?\s*(?:of\s+|de\s+)?(" + _MONTH_RE + r")\s*,?\s*(\d{4})\b", re.IGNORECASE
        ),
    ),
    (
        "mdy",
        re.compile(r"\b(" + _MONTH_RE + r")\s*,?\s*(?:the\s+)?(\d{1,2})" + _ORD + r"\s*,?\s*(\d{4})\b", re.IGNORECASE),
    ),
]
# Clock-time forms, matched in this order; a later form never re-reads text an earlier one matched ("2:30 PM" is not
# also 02:30, "14 h 30" is not also 14:00).
_MERIDIEM_TIME_RE = re.compile(r"\b(1[0-2]|0?[1-9])(?:[:.]([0-5]\d))?\s*(a\.?m\.?|p\.?m\.?)(?!\w)", re.IGNORECASE)
_HOUR_MINUTE_RE = re.compile(r"\b([01]?\d|2[0-3])\s?[:h]\s?([0-5]\d)\b", re.IGNORECASE)
_HOUR_ONLY_RE = re.compile(r"\b([01]?\d|2[0-3])\s?h\b(?!\w)", re.IGNORECASE)
_OCLOCK_RE = re.compile(r"\b(1[0-2]|0?[1-9])\s+o'?clock\b", re.IGNORECASE)
# Hours written with "h" after one of these words are a duration ("dans 2h", "within 1h", "every 4h"), not a clock
# time; colon times ("for 10:30") stay clock times.
_DURATION_CUE_RE = re.compile(
    r"\b(?:dans|d'ici|sous|en|pendant|toutes les|within|in|for|every)\s+(?:the\s+next\s+|les\s+|the\s+)?$",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"(?<![\d/.\-:])\b(1[89]\d{2}|20[0-4]\d)\b(?![\d/.\-:])")


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_text(text: str) -> str:
    """Casefolded, straight apostrophes, collapsed whitespace (lexicon matching)."""
    text = (text or "").replace("’", "'").replace("‘", "'").replace(" ", " ")
    return re.sub(r"\s+", " ", text.casefold()).strip()


def canonical_text(text: str) -> str:
    """Form compared across pair worlds: casefolded, accents and punctuation removed."""
    text = strip_accents(normalize_text(text))
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text)).strip()


def digit_words_to_digits(text: str) -> str:
    """'one nine eight two' -> '1982'; runs of at least two digit words only (FR 'un' is also an article)."""

    def repl(match: re.Match) -> str:
        words = re.split(r"[\s\-]+", match.group(0).strip())
        return "".join(DIGIT_WORDS[w.casefold()] for w in words if w)

    return _DIGIT_WORD_RE.sub(repl, text or "")


def month_number(token: str) -> int | None:
    return _MONTH_ALIASES.get(token.casefold().rstrip("."))


def _iso(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _date_readings(kind: str, groups: tuple[str, ...], lang: str | None) -> list[str]:
    a, b, c = groups
    candidates: list[str | None] = []
    if kind == "iso":
        candidates.append(_iso(int(a), int(b), int(c)))
    elif kind == "numeric":
        first, second, year = int(a), int(b), int(c)
        if lang == "en":
            candidates.append(_iso(year, first, second))
        elif lang == "fr":
            candidates.append(_iso(year, second, first))
        else:
            candidates.append(_iso(year, second, first))
            candidates.append(_iso(year, first, second))
    elif kind == "dmy":
        month = month_number(b)
        if month:
            candidates.append(_iso(int(c), month, int(a)))
    else:
        month = month_number(a)
        if month:
            candidates.append(_iso(int(c), month, int(b)))
    readings: list[str] = []
    for candidate in candidates:
        if candidate and candidate not in readings:
            readings.append(candidate)
    return readings


def extract_date_mentions(text: str, lang: str | None = None) -> list[tuple[str, ...]]:
    """Every full date said in the text, in spoken order, each as its possible ISO readings (an ambiguous numeric
    date read both ways when `lang` is None)."""
    text = digit_words_to_digits(text or "")
    mentions: list[tuple[int, tuple[str, ...]]] = []
    for kind, pattern in _DATE_PATTERNS:
        for match in pattern.finditer(text):
            readings = _date_readings(kind, match.groups(), lang)
            if readings:
                mentions.append((match.start(), tuple(readings)))
    return [readings for _, readings in sorted(mentions)]


def extract_dates(text: str, lang: str | None = None) -> list[str]:
    """Every full date (day, month, year) in the text as ISO. Ambiguous numeric dates yield both readings when
    `lang` is None, the local convention otherwise (en: month/day, fr: day/month)."""
    text = digit_words_to_digits(text or "")
    found: list[str] = []
    for kind, pattern in _DATE_PATTERNS:
        for match in pattern.finditer(text):
            for candidate in _date_readings(kind, match.groups(), lang):
                if candidate not in found:
                    found.append(candidate)
    return found


def _clock_readings(hour: int, minute: int) -> tuple[str, ...]:
    """A time said without a.m./p.m.: hours 1-11 read both ways (a 12-hour clock), others one way."""
    readings = [f"{hour:02d}:{minute:02d}"]
    if 1 <= hour <= 11:
        readings.append(f"{hour + 12:02d}:{minute:02d}")
    return tuple(readings)


def extract_time_mentions(text: str) -> list[tuple[str, ...]]:
    """Every clock time said in the text, in spoken order, each as its possible HH:MM readings."""
    text = text or ""
    taken: list[tuple[int, int]] = []
    mentions: list[tuple[int, tuple[str, ...]]] = []

    def free(match: re.Match) -> bool:
        return all(match.end() <= start or match.start() >= end for start, end in taken)

    for match in _MERIDIEM_TIME_RE.finditer(text):
        hour, minute = int(match.group(1)), int(match.group(2) or 0)
        meridiem = match.group(3).replace(".", "").casefold()
        if meridiem == "pm" and hour != 12:
            hour += 12
        if meridiem == "am" and hour == 12:
            hour = 0
        taken.append(match.span())
        mentions.append((match.start(), (f"{hour:02d}:{minute:02d}",)))
    for pattern in (_HOUR_MINUTE_RE, _HOUR_ONLY_RE, _OCLOCK_RE):
        for match in pattern.finditer(text):
            if not free(match):
                continue
            taken.append(match.span())
            spoken_in_hours = pattern is not _OCLOCK_RE and ":" not in match.group(0)
            if spoken_in_hours and _DURATION_CUE_RE.search(text[: match.start()]):
                continue
            minute = int(match.group(2)) if pattern is _HOUR_MINUTE_RE else 0
            mentions.append((match.start(), _clock_readings(int(match.group(1)), minute)))
    return [readings for _, readings in sorted(mentions)]


def extract_times(text: str) -> list[str]:
    """Clock times as HH:MM, in spoken order, each mention's first reading once."""
    found: list[str] = []
    for readings in extract_time_mentions(text):
        if readings[0] not in found:
            found.append(readings[0])
    return found


def extract_years(text: str) -> list[int]:
    """Standalone four-digit years (not part of a numeric date)."""
    text = digit_words_to_digits(text or "")
    return sorted({int(m.group(1)) for m in _YEAR_RE.finditer(text)})


def render_date(iso: str, lang: str, style: str = "dmy") -> str:
    """'1982-03-12' -> '12 March 1982' / '12 mars 1982' / 'March 12, 1982' / '12/03/1982'."""
    year, month, day = (int(part) for part in iso.split("-"))
    if style == "numeric":
        return f"{day:02d}/{month:02d}/{year}"
    name = (MONTHS_FR if lang == "fr" else MONTHS_EN)[month - 1]
    if style == "mdy":
        return f"{name.capitalize()} {day}, {year}"
    return f"{day} {name if lang == 'fr' else name.capitalize()} {year}"


_DIGIT_NAMES = {
    "en": ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"),
    "fr": ("zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf"),
}


def say_digits(digits: str, lang: str) -> str:
    """'82' -> 'eight two' / 'huit deux': digits said one by one."""
    names = _DIGIT_NAMES["fr" if lang == "fr" else "en"]
    return " ".join(names[int(d)] for d in digits if d.isdigit())


def render_date_digits(iso: str, lang: str) -> str:
    """Digit-by-digit reading with the month as a word: 'one two, March, one nine eight two'."""
    year, month, day = iso.split("-")
    name = (MONTHS_FR if lang == "fr" else MONTHS_EN)[int(month) - 1]
    return f"{say_digits(day, lang)}, {name if lang == 'fr' else name.capitalize()}, {say_digits(year, lang)}"


def spell_letters(value: str) -> str:
    """'Marie-Anne' -> 'M-A-R-I-E-A-N-N-E' (letters only, hyphen separated)."""
    return "-".join(ch.upper() for ch in (value or "") if ch.isalpha())


_LETTER = r"[^\W\d_]"
_UPPER = r"[A-ZÀ-ÖØ-Þ]"
_SPELLED_RUN_RES = [
    re.compile(rf"(?<!{_LETTER})({_LETTER})(?:\s?-\s?{_LETTER}){{2,}}(?!{_LETTER})"),  # R-E-I-D, any case
    re.compile(rf"(?<!{_LETTER})({_UPPER})(?:,\s?{_UPPER}){{2,}}(?!{_LETTER})"),  # R, E, I, D
    re.compile(rf"(?<!{_LETTER})({_UPPER})(?:\s{_UPPER}){{2,}}(?!{_LETTER})"),  # R E I D
]


def extract_spelled_runs(text: str) -> list[str]:
    """Runs of at least three single letters with one consistent separator ('R-E-I-D', 'R, E, I, D',
    'R E I D') joined back into words, in order of appearance."""
    hits: list[tuple[int, int, str]] = []
    for pattern in _SPELLED_RUN_RES:
        for match in pattern.finditer(text or ""):
            letters = [ch for ch in re.split(r"[\s\-,]+", match.group(0)) if ch]
            hits.append((match.start(), -match.end(), "".join(letters)))
    hits.sort()
    runs: list[str] = []
    last_end = -1
    for start, neg_end, word in hits:
        if start < last_end:
            continue
        runs.append(word)
        last_end = -neg_end
    return runs


_ALPHABET_ITEM = rf"(?<!{_LETTER})({_LETTER})\s+(?:as in|comme)\s+{_LETTER}+(?:[\-'’]{_LETTER}+)*"
_ALPHABET_ITEM_RE = re.compile(_ALPHABET_ITEM, re.IGNORECASE)
_ALPHABET_RUN_RE = re.compile(rf"{_ALPHABET_ITEM}(?:\s*,\s*{_ALPHABET_ITEM})+", re.IGNORECASE)


def extract_alphabet_runs(text: str) -> list[str]:
    """Runs of at least two letters given with a spelling alphabet ('R as in Robert, E as in Edward, I as in Ida,
    D as in David' / 'D comme Daniel, ...') joined back into upper-case words, in order of appearance."""
    runs: list[str] = []
    for match in _ALPHABET_RUN_RE.finditer(text or ""):
        letters = [strip_accents(m.group(1)).upper() for m in _ALPHABET_ITEM_RE.finditer(match.group(0))]
        runs.append("".join(letters))
    return runs
