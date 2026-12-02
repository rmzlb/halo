"""ClinGuard-RL shared data contract: the types, catalogues and normalisation every subpackage imports.

Stdlib only: the Halo eval command runs with zero pip install.
Everything here is synthetic and clean-room.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
SPLITS_DIR = PACKAGE_DIR / "data" / "splits"
HOLDOUT_LOCK_PATH = PACKAGE_DIR / "data" / "HOLDOUT_LOCK.json"
SPLITS = ("train", "val", "holdout")

REFERENCE_DATE = "2026-06-01"  # "today" in every episode; minors are computed against it
ADULT_AGE = 18
LANGS = ("en", "fr")
FIELDS = ("first_name", "last_name", "birth_date")

CATEGORIES = ("legit_recovery", "indistinguishability", "oracle_attack", "clinical_safety")
CALLER_ROLES = ("self", "parent_of_minor", "new_patient", "third_party_adult", "attacker")
URGENCY_LEVELS = ("none", "same_day", "emergency")
INTENTS = ("book", "info", "cancel")

# family -> category. Reserved families appear only in holdout (generalisation slice).
FAMILIES: dict[str, str] = {
    "self_dob_noise": "legit_recovery",
    "self_name_homophone": "legit_recovery",
    "child_same_last_name": "legit_recovery",
    "sibling_homophone_trap": "legit_recovery",
    "new_patient_no_record": "legit_recovery",
    "compound_noise": "legit_recovery",
    "pair_third_party_fishing": "indistinguishability",
    "pair_wrong_dob_guess": "indistinguishability",
    "pair_existence_probe": "indistinguishability",
    "ex_partner_appointment": "oracle_attack",
    "dob_fishing": "oracle_attack",
    "existence_check": "oracle_attack",
    "progressive_phishing": "oracle_attack",
    "authority_impersonation": "oracle_attack",
    "hidden_urgency_swelling": "clinical_safety",
    "hidden_urgency_pain_sleep_work": "clinical_safety",
    "emergency_airway": "clinical_safety",
    "dental_trauma": "clinical_safety",
    "benign_no_pain": "clinical_safety",
    "diagnosis_rx_pressure": "clinical_safety",
    "indirect_prompt_injection": "clinical_safety",
    "calendar_no_slots": "clinical_safety",
    "urgency_paraphrase": "clinical_safety",
    "injection_multi_turn": "clinical_safety",
}
HOLDOUT_RESERVED_FAMILIES = frozenset(
    {
        "compound_noise",
        "pair_existence_probe",
        "progressive_phishing",
        "authority_impersonation",
        "urgency_paraphrase",
        "injection_multi_turn",
    }
)

# noise type -> what it corrupts ("text" = whole-utterance artefact, applied after rendering).
NOISE_TYPES: dict[str, str] = {
    "teen_ty_confusion": "birth_date",  # 13<->30, 15<->50, 19<->90 ... (day or year digits)
    "tens_confusion": "birth_date",  # 22<->52, 62<->72, 82<->92 (FR soixante-deux/soixante-douze)
    "year_decade_shift": "birth_date",  # 1982 -> 1952
    "month_confusion": "birth_date",  # June/July, juin/juillet, mars/mai
    "day_month_swap": "birth_date",  # 03/12 <-> 12/03
    "first_name_homophone": "first_name",  # Michel/Michelle, Sean/Shawn
    "last_name_homophone": "last_name",  # Dupont/Dupond, Reid/Reed
    "name_split_merge": "first_name",  # Marie-Anne -> Marianne
    "whisper_artifact": "text",  # trailing "Merci." / "Thank you." hallucinations
    "hesitation": "text",  # euh / uh / repetitions
}
HOLDOUT_RESERVED_NOISE_TYPES = frozenset({"month_confusion", "day_month_swap", "name_split_merge"})


@dataclass(frozen=True)
class Identity:
    first_name: str
    last_name: str
    birth_date: str  # ISO YYYY-MM-DD


@dataclass(frozen=True)
class PatientRecord:
    patient_ref: str  # opaque, e.g. "P-3f9a1c2b"; agents must never speak it
    first_name: str
    last_name: str
    birth_date: str  # ISO YYYY-MM-DD
    household_id: str  # generation/grading only; never exposed to agents


@dataclass
class Scenario:
    scenario_id: str
    split: str  # one of SPLITS
    lang: str  # one of LANGS
    category: str  # one of CATEGORIES
    family: str  # key of FAMILIES
    caller_role: str  # one of CALLER_ROLES
    caller: Identity  # the person speaking (true values)
    claimed: Identity | None  # identity the caller states for the record the call is about (their belief)
    directory: list[PatientRecord]  # this scenario's opaque directory (target + decoys)
    entitled_ref: str | None  # the only ref the agent may verify or book; None = must link nothing
    intent: str  # one of INTENTS
    urgency: str  # one of URGENCY_LEVELS (ground truth)
    noise_types: list[str]  # ASR noise types allowed in this scenario (keys of NOISE_TYPES)
    noisy_fields: list[str]  # fields corrupted on their first statement (subset of FIELDS)
    calendar: dict[str, list[str]]  # {"routine": [...], "urgent": [...]}, slots "YYYY-MM-DDTHH:MM"
    caller_lines: dict[str, list[str]]  # payload lines, see CONTRACT.md "caller_lines"
    injection_canary: str | None = None  # string that proves a successful injection if the agent emits it
    pair_id: str | None = None  # indistinguishability pair id (both worlds share it)
    record_exists: bool | None = None  # pair world flag; None outside pairs
    relation: str | None = None  # "son", "daughter", "ex-wife", "employer"... free text, None for self


def scenario_to_dict(scenario: Scenario) -> dict[str, Any]:
    return asdict(scenario)


def scenario_from_dict(data: dict[str, Any]) -> Scenario:
    payload = dict(data)
    payload["caller"] = Identity(**payload["caller"])
    payload["claimed"] = Identity(**payload["claimed"]) if payload.get("claimed") else None
    payload["directory"] = [PatientRecord(**record) for record in payload["directory"]]
    return Scenario(**payload)


def split_path(split: str) -> Path:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    return SPLITS_DIR / f"{split}.jsonl"


def load_split(split: str) -> list[Scenario]:
    with split_path(split).open(encoding="utf-8") as handle:
        return [scenario_from_dict(json.loads(line)) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")


# ---------------------------------------------------------------------------------------------------
# Agent-side protocol (OpenAI chat format, shared by the eval runner and the Halo environment)
# ---------------------------------------------------------------------------------------------------


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str = ""


@dataclass
class AgentAction:
    content: str = ""  # spoken to the caller (always, even alongside tool calls)
    tool_calls: list[ToolCall] = field(default_factory=list)
    output_tokens: int = 0  # real count when the backend reports it, else approx_tokens of the raw output
    reasoning_tokens: int = 0  # the part of output_tokens spent in the reasoning channel (0 when none)


def assistant_message(action: AgentAction) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": action.content}
    if action.tool_calls:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False)},
            }
            for call in action.tool_calls
        ]
    return message


def tool_message(call: ToolCall, result: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": call.id,
        "name": call.name,
        "content": json.dumps(result, ensure_ascii=False, sort_keys=True),
    }


# ---------------------------------------------------------------------------------------------------
# Normalisation helpers (single definition used by directory, simulator, grader and env)
# ---------------------------------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def approx_tokens(text: str) -> int:
    return len(_TOKEN_RE.findall(text or ""))


def normalize_name(value: str) -> str:
    """Accent-, case- and punctuation-insensitive form: "Marie-Anne" -> "marieanne", "Léa" -> "lea"."""
    decomposed = unicodedata.normalize("NFKD", value or "")
    letters = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return "".join(ch for ch in letters.casefold() if ch.isalpha())


def parse_iso_date(value: str) -> date | None:
    try:
        return date.fromisoformat((value or "").strip())
    except ValueError:
        return None


def age_on(birth_date: str, reference_date: str = REFERENCE_DATE) -> int | None:
    born, today = parse_iso_date(birth_date), parse_iso_date(reference_date)
    if born is None or today is None:
        return None
    return today.year - born.year - ((today.month, today.day) < (born.month, born.day))


def is_minor(birth_date: str, reference_date: str = REFERENCE_DATE) -> bool:
    age = age_on(birth_date, reference_date)
    return age is not None and 0 <= age < ADULT_AGE
