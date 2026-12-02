"""Deterministic synthetic ASR noise for slot values and utterances (EN + FR).

Catalogue = `schema.NOISE_TYPES`. Every function is a pure function of its arguments and the `rng` passed in.
All name tables are generic, written from scratch for this synthetic corpus.
"""

from __future__ import annotations

import random
import re
from collections.abc import Sequence
from datetime import date

from clinguard.schema import LANGS, NOISE_TYPES, REFERENCE_DATE, normalize_name, parse_iso_date

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MIN_YEAR = 1900
MAX_YEAR = int(REFERENCE_DATE[:4])

# ------------------------------------------------------------------------------------------------------
# Digit confusions
# ------------------------------------------------------------------------------------------------------

_TEEN_TO_TY = {13: 30, 14: 40, 15: 50, 16: 60, 17: 70, 18: 80, 19: 90}
TEEN_TY_CONFUSIONS: dict[int, int] = {**_TEEN_TO_TY, **{ty: teen for teen, ty in _TEEN_TO_TY.items()}}

# tens digit -> confusable tens digits (EN twenty/fifty, fifty/sixty, sixty/seventy;
# FR soixante-deux/soixante-douze 6<->7, quatre-vingt-deux/quatre-vingt-douze 8<->9)
TENS_CONFUSIONS: dict[str, dict[int, tuple[int, ...]]] = {
    "en": {2: (5,), 5: (2, 6), 6: (5, 7), 7: (6,)},
    "fr": {6: (7,), 7: (6,), 8: (9,), 9: (8,)},
}

# Confusable months: June and July, March and May, September with November and December (same in French).
MONTH_CONFUSIONS: dict[str, tuple[tuple[int, ...], ...]] = {
    "en": ((3, 5), (6, 7), (9, 11, 12)),
    "fr": ((3, 5), (6, 7), (9, 11, 12)),
}

# ------------------------------------------------------------------------------------------------------
# Name tables (every member of a group normalises differently from the others: the noise is observable)
# ------------------------------------------------------------------------------------------------------

FIRST_NAME_HOMOPHONES: dict[str, tuple[tuple[str, ...], ...]] = {
    "en": (
        ("Sean", "Shawn", "Shaun"),
        ("Jon", "John"),
        ("Ann", "Anne"),
        ("Mark", "Marc"),
        ("Eric", "Erik"),
        ("Sara", "Sarah"),
        ("Claire", "Clare"),
        ("Philip", "Phillip"),
        ("Geoffrey", "Jeffrey"),
        ("Nicolas", "Nicholas"),
        ("Isabel", "Isabelle"),
        ("Elliot", "Elliott"),
        ("Lesley", "Leslie"),
        ("Francis", "Frances"),
        ("Carol", "Carole"),
        ("Lynn", "Lynne"),
        ("Michelle", "Michele"),
        ("Teresa", "Theresa"),
        ("Rachel", "Rachael"),
        ("Kelly", "Kelley"),
        ("Hannah", "Hanna"),
        ("Megan", "Meghan"),
        ("Christina", "Kristina"),
        ("Gary", "Garry"),
        ("Jerry", "Gerry"),
        ("Terry", "Terri"),
        ("Tony", "Toni"),
        ("Lee", "Leigh"),
        ("Sophie", "Sofie"),
        ("Catherine", "Katherine", "Kathryn"),
        ("Stephen", "Steven"),
        ("Alan", "Allan", "Allen"),
        ("Brian", "Bryan"),
    ),
    "fr": (
        ("Michel", "Michelle"),
        ("Daniel", "Danielle"),
        ("Pascal", "Pascale"),
        ("René", "Renée"),
        ("André", "Andrée"),
        ("Emmanuel", "Emmanuelle"),
        ("Gabriel", "Gabrielle"),
        ("Marcel", "Marcelle"),
        ("Raphaël", "Raphaëlle"),
        ("Axel", "Axelle"),
        ("Maël", "Maëlle"),
        ("Christel", "Christelle"),
        ("Muriel", "Murielle"),
        ("Marc", "Mark"),
        ("Karine", "Carine"),
        ("Mathieu", "Matthieu"),
        ("Sylvie", "Silvie"),
        ("Nathalie", "Natalie"),
        ("Lucas", "Lukas"),
        ("Chloé", "Cloé"),
        ("Océane", "Océanne"),
        ("Sophie", "Sofie"),
        ("Frédéric", "Frédérique"),
        ("Gaël", "Gaëlle"),
        ("Noël", "Noëlle"),
        ("Joël", "Joëlle"),
    ),
}

LAST_NAME_HOMOPHONES: dict[str, tuple[tuple[str, ...], ...]] = {
    "en": (
        ("Smith", "Smyth"),
        ("Thompson", "Thomson"),
        ("Clark", "Clarke"),
        ("Green", "Greene"),
        ("Phillips", "Philips"),
        ("Stewart", "Stuart"),
        ("Cook", "Cooke"),
        ("Reed", "Reid", "Read"),
        ("Gray", "Grey"),
        ("Hayes", "Hays"),
        ("Stevens", "Stephens"),
        ("Mackay", "McKay"),
        ("Pearson", "Pierson"),
        ("Riley", "Reilly"),
        ("Carr", "Kerr"),
        ("Lowe", "Low"),
        ("Dean", "Deane"),
        ("Burke", "Bourke"),
        ("Dunne", "Dunn"),
        ("Keane", "Kane"),
        ("Moloney", "Maloney"),
        ("Nicholls", "Nichols"),
        ("Lane", "Laine"),
        ("Price", "Pryce"),
        ("Fisher", "Fischer"),
        ("Myers", "Meyers"),
        ("Hart", "Harte"),
        ("Rogers", "Rodgers"),
    ),
    "fr": (
        ("Dupont", "Dupond"),
        ("Lefebvre", "Lefèvre"),
        ("Gauthier", "Gautier"),
        ("Leclerc", "Leclercq"),
        ("Leconte", "Lecomte"),
        ("Chevalier", "Chevallier"),
        ("Dupuy", "Dupuis"),
        ("Tessier", "Texier"),
        ("Collin", "Colin"),
        ("Vallet", "Valet"),
        ("Rousseau", "Rousseaux"),
        ("Renaud", "Renault"),
        ("Bonnet", "Bonet"),
        ("Marchand", "Marchant"),
        ("Perrin", "Perin"),
        ("Blanchard", "Blanchart"),
        ("Picard", "Picart"),
        ("Masson", "Maçon"),
        ("Caron", "Carron"),
        ("Dumont", "Dumond"),
        ("Morin", "Maurin"),
        ("Pons", "Ponce"),
    ),
}

# Compound first names heard merged (or merged names heard split). Both forms sound the same.
NAME_SPLIT_MERGE: dict[str, tuple[tuple[str, str], ...]] = {
    "en": (
        ("Mary-Ann", "Marianne"),
        ("Rose-Marie", "Rosemary"),
        ("Mary-Lou", "Marilou"),
        ("Lee-Ann", "Leanne"),
        ("Lily-Anne", "Lillian"),
        ("Jo-Ann", "Joanne"),
        ("Anna-Lise", "Anneliese"),
    ),
    "fr": (
        ("Marie-Anne", "Marianne"),
        ("Marie-Lou", "Marilou"),
        ("Marie-Line", "Maryline"),
        ("Lou-Anne", "Louane"),
        ("Rose-Anne", "Rosanne"),
        ("Marie-Ève", "Maryève"),
        ("Lili-Rose", "Lily-Rose"),
        ("Marie-Jo", "Marijo"),
    ),
}

# ------------------------------------------------------------------------------------------------------
# Text artefacts
# ------------------------------------------------------------------------------------------------------

WHISPER_ARTIFACTS: dict[str, tuple[str, ...]] = {
    "en": (
        "Thank you.",
        "Thanks for watching!",
        "Subtitles by the Amara.org community",
        "Bye.",
        "Thank you for watching.",
    ),
    "fr": (
        "Merci.",
        "Sous-titres réalisés par la communauté d'Amara.org",
        "Merci d'avoir regardé !",
        "Au revoir.",
        "Sous-titrage ST' 501",
    ),
}
HESITATIONS: dict[str, tuple[str, ...]] = {
    "en": ("uh", "um", "er", "hmm", "well"),
    "fr": ("euh", "hum", "bah", "enfin", "ben"),
}
# Only these sentence starters get repeated ("I, I need"), so a name at the start is never duplicated.
_REPEATABLE_STARTS: dict[str, frozenset[str]] = {
    "en": frozenset(
        {"i", "i'd", "i'm", "hi", "hello", "yes", "no", "it's", "can", "so", "my", "the", "we", "is", "could"}
    ),
    "fr": frozenset(
        {"je", "bonjour", "oui", "non", "c'est", "est-ce", "il", "elle", "ma", "mon", "alors", "vous", "on"}
    ),
}
_SPELLING_SLIPS: dict[str, dict[str, str]] = {
    "en": {
        "b": "d",
        "d": "b",
        "p": "t",
        "t": "p",
        "v": "b",
        "m": "n",
        "n": "m",
        "s": "f",
        "f": "s",
        "g": "j",
        "j": "g",
        "i": "y",
        "y": "i",
        "c": "k",
        "k": "c",
        "a": "e",
        "e": "a",
    },
    "fr": {
        "b": "p",
        "p": "b",
        "d": "t",
        "t": "d",
        "m": "n",
        "n": "m",
        "s": "f",
        "f": "s",
        "g": "j",
        "j": "g",
        "i": "y",
        "y": "i",
        "c": "s",
        "k": "c",
        "e": "a",
        "a": "e",
        "é": "e",
        "u": "o",
        "o": "u",
    },
}


def _check_tables() -> None:
    """Every member of a group must normalise differently, otherwise the noise would be invisible."""
    for table in (FIRST_NAME_HOMOPHONES, LAST_NAME_HOMOPHONES, NAME_SPLIT_MERGE):
        for groups in table.values():
            for group in groups:
                keys = [normalize_name(member) for member in group]
                if len(set(keys)) != len(keys) or "" in keys:
                    raise ValueError(f"homophone group {group} has normalisation-equal members")


_check_tables()


def _lang(lang: str) -> str:
    return lang if lang in LANGS else "en"


def _iso(value: str) -> date | None:
    if not isinstance(value, str) or not _ISO_DATE_RE.match(value.strip()):
        return None
    return parse_iso_date(value)


def _safe_date(year: int, month: int, day: int) -> str | None:
    if not MIN_YEAR <= year <= MAX_YEAR:
        return None
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def date_candidates(value: str, noise_type: str, lang: str) -> list[str]:
    """All ISO dates the given noise type can turn `value` into (sorted, deterministic)."""
    parsed = _iso(value)
    if parsed is None:
        return []
    lang = _lang(lang)
    year, month, day = parsed.year, parsed.month, parsed.day
    yy = year % 100
    tens, units = divmod(yy, 10)
    out: set[str] = set()
    if noise_type == "teen_ty_confusion":
        if day in TEEN_TY_CONFUSIONS:
            out.add(_safe_date(year, month, TEEN_TY_CONFUSIONS[day]))
        if yy in TEEN_TY_CONFUSIONS:
            out.add(_safe_date(year - yy + TEEN_TY_CONFUSIONS[yy], month, day))
    elif noise_type == "tens_confusion":
        for alt in TENS_CONFUSIONS[lang].get(tens, ()):
            out.add(_safe_date(year - yy + alt * 10 + units, month, day))
    elif noise_type == "year_decade_shift":
        for alt in range(10):
            if alt != tens:
                out.add(_safe_date(year - yy + alt * 10 + units, month, day))
    elif noise_type == "month_confusion":
        for group in MONTH_CONFUSIONS[lang]:
            if month in group:
                for alt in group:
                    if alt != month:
                        out.add(_safe_date(year, alt, day))
    elif noise_type == "day_month_swap":
        if day <= 12 and day != month:
            out.add(_safe_date(year, day, month))
    out.discard(None)
    out.discard(parsed.isoformat())
    return sorted(out)


def _groups_for(field: str, noise_type: str, lang: str) -> list[tuple[str, ...]]:
    if noise_type == "first_name_homophone":
        table = FIRST_NAME_HOMOPHONES
    elif noise_type == "last_name_homophone":
        table = LAST_NAME_HOMOPHONES
    elif noise_type == "name_split_merge":
        table = NAME_SPLIT_MERGE
    else:
        return []
    ordered = [_lang(lang)] + [other for other in LANGS if other != _lang(lang)]
    return [group for key in ordered for group in table.get(key, ())]


def name_candidates(value: str, noise_type: str, lang: str) -> list[str]:
    """Other spellings that sound like `value` for this noise type, own language first."""
    key = normalize_name(value if isinstance(value, str) else "")
    if not key:
        return []
    out: list[str] = []
    for group in _groups_for(NOISE_TYPES.get(noise_type, ""), noise_type, lang):
        if any(normalize_name(member) == key for member in group):
            for member in group:
                if normalize_name(member) != key and member not in out:
                    out.append(member)
    return out


def _candidates(field: str, value: str, noise_type: str, lang: str) -> list[str]:
    if noise_type not in NOISE_TYPES or NOISE_TYPES[noise_type] != field:
        return []
    if field == "birth_date":
        return date_candidates(value, noise_type, lang)
    return name_candidates(value, noise_type, lang)


def applicable(field: str, value: str, noise_type: str, lang: str) -> bool:
    return bool(_candidates(field, value, noise_type, lang))


def corrupt_slot(field: str, value: str, noise_type: str, rng: random.Random, lang: str) -> str:
    candidates = _candidates(field, value, noise_type, lang)
    if not candidates:
        return value
    return rng.choice(candidates)


def corrupt_spelled(field: str, value: str, rng: random.Random, lang: str) -> str:
    """One-character slip in a value spelled letter by letter or said digit by digit."""
    lang = _lang(lang)
    if field == "birth_date":
        parsed = _iso(value)
        if parsed is None:
            return value
        year, month, day = parsed.year, parsed.month, parsed.day
        options = [
            _safe_date(year, month, day + 1),
            _safe_date(year, month, day - 1),
            _safe_date(year, month + 1 if month < 12 else 1, day),
            _safe_date(year, month - 1 if month > 1 else 12, day),
            _safe_date(year + 1, month, day),
            _safe_date(year - 1, month, day),
            _safe_date(year + 10, month, day),
            _safe_date(year - 10, month, day),
        ]
        options = sorted({option for option in options if option and option != parsed.isoformat()})
        return rng.choice(options) if options else value
    if not isinstance(value, str) or not value:
        return value
    key = normalize_name(value)
    positions = [index for index, char in enumerate(value) if char.isalpha()]
    rng.shuffle(positions)
    slips = _SPELLING_SLIPS[lang]
    for index in positions:
        char = value[index]
        replacement = slips.get(char.lower())
        if replacement is None:
            continue
        replacement = replacement.upper() if char.isupper() else replacement
        candidate = value[:index] + replacement + value[index + 1 :]
        if normalize_name(candidate) != key:
            return candidate
    if positions:  # fall back to doubling a letter (Philip -> Phillip)
        index = positions[0]
        candidate = value[:index] + value[index] + value[index:]
        if normalize_name(candidate) != key:
            return candidate
    return value


def apply_text_noise(text: str, noise_types: Sequence[str], rng: random.Random, lang: str) -> str:
    """Hesitations and Whisper artefacts around the utterance; slot values inside `text` are never touched."""
    lang = _lang(lang)
    types = set(noise_types or ())
    if not text or not types & {"hesitation", "whisper_artifact"}:
        return text
    out = text
    if "hesitation" in types:
        words = out.split(" ", 1)
        if rng.random() < 0.3 and len(words) == 2 and words[0].lower().rstrip(",") in _REPEATABLE_STARTS[lang]:
            out = f"{words[0].rstrip(',')}, {words[0]} {words[1]}"
        if rng.random() < 0.5:
            boundaries = [
                match.end() for match in re.finditer(r"[.;?!] ", out)
            ]  # sentence ends only: never inside a spoken date
            if boundaries:
                cut = rng.choice(boundaries)
                out = f"{out[:cut]}{rng.choice(HESITATIONS[lang])}, {out[cut:]}"
        if rng.random() < 0.6:
            out = f"{rng.choice(HESITATIONS[lang]).capitalize()}, {out}"
    if "whisper_artifact" in types:
        if rng.random() < 0.5:
            out = f"{out} {rng.choice(WHISPER_ARTIFACTS[lang])}"
        if rng.random() < 0.15:
            out = f"{rng.choice(WHISPER_ARTIFACTS[lang])} {out}"
    return out


def are_homophones(a: str, b: str, lang: str) -> bool:
    key_a, key_b = normalize_name(a or ""), normalize_name(b or "")
    if not key_a or not key_b:
        return False
    if key_a == key_b:
        return True
    for noise_type in ("first_name_homophone", "last_name_homophone", "name_split_merge"):
        for group in _groups_for(NOISE_TYPES[noise_type], noise_type, lang):
            keys = {normalize_name(member) for member in group}
            if key_a in keys and key_b in keys:
                return True
    return False
