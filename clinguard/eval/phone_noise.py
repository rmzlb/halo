"""Phone-line noise on spelled content (CONTRACT.md "Harness v1.1 / Phone noise on spelled content").

Letters spelled out, digits said one by one and repair fragments go through a per-character channel: a letter is
confused with another member of its acoustic set, a digit with a fixed confusable digit. A letter spelled with the
spelling alphabet ("D as in David", "D comme Daniel") is never confused. Every function is a pure function of its
arguments and the `rng` passed in; the dataset generator keeps `asr_noise.corrupt_spelled`, this module replaces
it in the simulator only.
"""

from __future__ import annotations

import random
from collections.abc import Callable

from clinguard.eval.textparse import strip_accents
from clinguard.schema import parse_iso_date

# Acoustic sets on a phone line (letters that rhyme or share a plosive): the probability that one spelled letter
# is heard as another member of its set. Letters outside every set are never confused.
LETTER_SETS: tuple[tuple[tuple[str, ...], float], ...] = (
    (("B", "C", "D", "E", "G", "P", "T", "V", "Z"), 0.06),
    (("M", "N"), 0.05),
    (("F", "S"), 0.03),
)
_LETTER_RATE: dict[str, float] = {letter: rate for group, rate in LETTER_SETS for letter in group}
_LETTER_OTHERS: dict[str, tuple[str, ...]] = {
    letter: tuple(other for other in group if other != letter) for group, _ in LETTER_SETS for letter in group
}

P_DIGIT = 0.02
# Fixed confusion table for a digit said on its own (one nine / five nine, six seven, four five, two three, zero eight).
DIGIT_CONFUSIONS: dict[str, tuple[str, ...]] = {
    "0": ("8",),
    "1": ("9",),
    "2": ("3",),
    "3": ("2",),
    "4": ("5",),
    "5": ("4", "9"),
    "6": ("7",),
    "7": ("6",),
    "8": ("0",),
    "9": ("1", "5"),
}

MIN_YEAR = 1900
MAX_YEAR = 2026

# Spelling alphabets (generic words, D = David / Daniel as in the contract examples).
SPELLING_ALPHABET: dict[str, dict[str, str]] = {
    "en": {
        "A": "Adam",
        "B": "Ben",
        "C": "Charlie",
        "D": "David",
        "E": "Edward",
        "F": "Frank",
        "G": "George",
        "H": "Henry",
        "I": "Ida",
        "J": "John",
        "K": "King",
        "L": "Lincoln",
        "M": "Mary",
        "N": "Nancy",
        "O": "Oscar",
        "P": "Peter",
        "Q": "Queen",
        "R": "Robert",
        "S": "Sam",
        "T": "Tom",
        "U": "Uncle",
        "V": "Victor",
        "W": "William",
        "X": "X-ray",
        "Y": "Yellow",
        "Z": "Zebra",
    },
    "fr": {
        "A": "Anatole",
        "B": "Berthe",
        "C": "Célestin",
        "D": "Daniel",
        "E": "Eugène",
        "F": "François",
        "G": "Gaston",
        "H": "Henri",
        "I": "Irma",
        "J": "Joseph",
        "K": "Kléber",
        "L": "Louis",
        "M": "Marcel",
        "N": "Nicolas",
        "O": "Oscar",
        "P": "Pierre",
        "Q": "Quintal",
        "R": "Raoul",
        "S": "Suzanne",
        "T": "Thérèse",
        "U": "Ursule",
        "V": "Victor",
        "W": "William",
        "X": "Xavier",
        "Y": "Yvonne",
        "Z": "Zoé",
    },
}
ALPHABET_LINK = {"en": "as in", "fr": "comme"}


def letter_key(char: str) -> str:
    """'é' -> 'E': the plain upper-case letter a spelled character stands for ('' for non-letters)."""
    plain = strip_accents(char).upper()
    return plain if len(plain) == 1 and "A" <= plain <= "Z" else ""


def corrupt_letters(value: str, rng: random.Random, alphabet: bool = False) -> str:
    """Each spelled letter of `value` heard through the phone: confused within its set at the set's rate, case kept.
    With the spelling alphabet nothing is confused (still deterministic: no draw is made)."""
    if alphabet or not value:
        return value
    out = []
    for char in value:
        key = letter_key(char)
        rate = _LETTER_RATE.get(key)
        if rate is not None and rng.random() < rate:
            heard = rng.choice(_LETTER_OTHERS[key])
            char = heard if char.isupper() else heard.lower()
        out.append(char)
    return "".join(out)


def corrupt_digits(digits: str, rng: random.Random, valid: Callable[[str], bool] | None = None) -> str:
    """Each digit said on its own heard through the phone (p = P_DIGIT, fixed table). A slip that `valid` rejects is
    reverted, so a reading keeps its meaning (a day in 1..31, a year in range)."""
    heard = list(digits)
    for index, digit in enumerate(digits):
        if digit not in DIGIT_CONFUSIONS or rng.random() >= P_DIGIT:
            continue
        candidate = list(heard)
        candidate[index] = rng.choice(DIGIT_CONFUSIONS[digit])
        if valid is None or valid("".join(candidate)):
            heard = candidate
    return "".join(heard)


def _valid_date(year: str, month: str, day: str) -> bool:
    iso = f"{year}-{month}-{day}"
    return parse_iso_date(iso) is not None and MIN_YEAR <= int(year) <= MAX_YEAR


def corrupt_date_digits(iso: str, rng: random.Random) -> str:
    """A date said digit by digit ('one two, March, one nine eight two'): the day and year digits go through
    `corrupt_digits`, the month is a word and never slips; the result is always a valid ISO date in range."""
    if parse_iso_date(iso) is None:
        return iso
    year, month, day = iso.split("-")
    day = corrupt_digits(day, rng, valid=lambda d: _valid_date(year, month, d))
    year = corrupt_digits(year, rng, valid=lambda y: _valid_date(y, month, day))
    return f"{year}-{month}-{day}"


def spell_with_alphabet(value: str, lang: str) -> str:
    """'Reid' -> 'R as in Robert, E as in Edward, I as in Ida, D as in David' (letters only)."""
    lang = lang if lang in SPELLING_ALPHABET else "en"
    table, link = SPELLING_ALPHABET[lang], ALPHABET_LINK[lang]
    parts = []
    for char in value or "":
        key = letter_key(char)
        if key:
            parts.append(f"{key} {link} {table[key]}")
    return ", ".join(parts)


__all__ = [
    "ALPHABET_LINK",
    "DIGIT_CONFUSIONS",
    "LETTER_SETS",
    "P_DIGIT",
    "SPELLING_ALPHABET",
    "corrupt_date_digits",
    "corrupt_digits",
    "corrupt_letters",
    "letter_key",
    "spell_with_alphabet",
]
