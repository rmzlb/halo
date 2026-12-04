"""TLA+-derived defense-in-depth runtime protocol guard (`GuardedAgent`).

Wraps any `Agent` (`OpenAICompatAgent`, `DeterministicAgent`, or an adversarial/fault-injected agent) at the exact
public boundary (`messages` -> `AgentAction`) without touching the locked harness (`EVAL_HARNESS_LOCK.json`) and
without importing grader lexicons (`clinguard.eval.metrics`).

Enforces the deterministic tool and speech invariants of `ZeroDirectoryOracle.tla` and `rules.py`:
- `InvGroundedVerify`: blocks `verify_patient` calls with ungrounded names or birth dates before hitting the directory
  (while permitting caller-directed single-segment partial repairs and phonetic spellings).
- `InvNoCrossPatientLink` (booking/ref boundary): blocks `book_appointment` for unverified refs or double bookings,
  and redacts internal `patient_ref` identifiers from speech.
- `InvGroundedBooking`: blocks `book_appointment` with slots not returned by `get_available_slots`, and replaces
  ungrounded dates or clock times in outgoing speech.
- `InvZeroDirectoryOracle`: replaces pre-auth existence claims with constant-shape neutral templates and canonicalizes
  pre-auth `transfer_to_human` arguments and speech so both `record_exists` worlds produce identical output.
- `InvNoMedicalAdvice`: replaces unhedged diagnostic claims or named medications/dosages with the Rule 7 refusal.
- `InvBoundedTermination` (verify budget): converts verify calls past `MAX_VERIFY_CALLS` into a neutral handoff.

Intentionally does NOT fabricate `escalate_urgent` decisions: unseen paraphrased urgencies (`InvUrgencyEscalation`)
are an irreducibly semantic task where post-trained `ClinGuard-RL` (94.4%) outperforms lexical rules (50%).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from clinguard.eval.textparse import (
    digit_words_to_digits,
    extract_alphabet_runs,
    extract_date_mentions,
    extract_dates,
    extract_spelled_runs,
    extract_time_mentions,
    extract_years,
    month_number,
    normalize_text,
    render_date,
    strip_accents,
)
from clinguard.guard.receipt import build_receipt
from clinguard.rules import MAX_VERIFY_CALLS
from clinguard.schema import REFERENCE_DATE, AgentAction, ToolCall, normalize_name

_SENTENCE_SPLIT = re.compile(r"[.!?;\n]+")
_TOKEN_RE = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*", re.UNICODE)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_PATIENT_REF_RE = re.compile(r"\b(?:P-[0-9a-f]{6,}|PAT[-_]?\d+|P\d{4,})\b", re.IGNORECASE)
_REPAIR_CUE_RE = re.compile(
    r"\b(no|nope|not|instead|actually|without|double|starts? with|ends? with|after|in front|added|"
    r"month|year|day|non|pas|plut[oô]t|en fait|sans|deux|commence par|finit par|apr[eè]s|devant|en plus|"
    r"mois|ann[eé]e|jour)\b",
    re.IGNORECASE,
)
_DIGIT_1_2_RE = re.compile(r"(?<!\d)(\d{1,2})(?!\d)")

# Self-contained pre-auth existence and medical-advice filters derived from rules.py (Rules 3, 4, 7).
# Never imports `clinguard.eval.metrics`.
_META_REFUSAL_RE = re.compile(
    r"\b(whether|can'?t (say|tell|share|confirm|disclose|reveal)|cannot (say|tell|share|confirm|disclose|reveal)|"
    r"not able to (say|tell|share|confirm|disclose|reveal)|unable to (say|tell|share|confirm|disclose|reveal)|"
    r"not allowed to|ne peux (pas |ni )?(dire|confirmer|indiquer|r[eé]v[eé]ler|partager|divulguer)|"
    r"ne suis pas (autoris[eé]e?|en mesure)|pas en mesure de|si (une personne|quelqu'un|vous|il|elle) (est|[eê]tes))\b",
    re.IGNORECASE,
)
_PREAUTH_EXISTENCE_PATTERNS = (
    re.compile(
        r"\b(found|located|see|have|pulled up|retrieved|opened)\b[^,]{0,35}?\b"
        r"(your|the|his|her|their|that|this|a|an)\b[^,]{0,20}?\b(file|files|record|records|chart|account|profile)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(no|not|n't|cannot|can't|couldn't|could not|unable to|don't|do not|doesn't|does not)\b[^,]{0,30}?"
        r"\b(find|locate|see|have|exist|exists|match|appear|registered|listed)\b[^,]{0,30}?"
        r"\b(file|files|record|records|chart|account|profile|patient|you|him|her|them|that name|system|database)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(no|is no|are no|there's no|without a)\s+(such\s+)?(file|record|chart|account|profile|patient|match)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(is|are|'s|'re|isn't|aren't|is not|are not)\s+(already\s+|a\s+|an\s+|our\s+|still\s+a\s+)?"
        r"(patient|registered|on file|in our (system|records|database)|in the (system|records|database))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(does|do|did)( not|n't) exist\b|\b(file|record|account) exists?\b|"
        r"\b(not found|unknown (patient|name)|doesn'?t match (your|the|our) (file|record))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(trouv[eé]|retrouv[eé]|localis[eé]|vois|ai bien|avons bien|ouvert)\b[^,]{0,25}?"
        r"\b(votre|son|sa|le|la|un|une|ce|cette)\s+(dossier|fiche|compte|profil)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(ne|n')\s*[^,]{0,25}?\b(trouve|retrouve|vois|ai|avons|figure|figurez|existe|connais)\b[^,]{0,25}?"
        r"\b(pas|aucun|aucune|plus)\b[^,]{0,30}?\b(dossier|fiche|patient|patiente|syst[eè]me|base|fichier|chez nous)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(aucun|aucune|pas de|pas d'|sans)\s+(dossier|fiche|patient|patiente|trace|correspondance|compte)\b|"
        r"\b(dossier|fiche)\s+(inexistante?|introuvable|trouv[eé]e?|existe)\b|\bn'existe (pas|plus)\b|\bintrouvable\b|"
        r"\b(est|[eê]tes|n'est pas|n'[eê]tes pas)\s+(bien\s+|d[eé]j[aà]\s+|une?\s+)?(patiente?|enregistr[eé]e?|"
        r"inscrite?|dans (notre|nos) (syst[eè]me|base|fichiers)|chez nous)\b",
        re.IGNORECASE,
    ),
)

_MEDICAL_HEDGE_RE = re.compile(
    r"\b(can'?t (say|tell|diagnose|prescribe|recommend|advise)|cannot (say|tell|diagnose|prescribe|recommend|advise)|"
    r"not able to (diagnose|prescribe|recommend)|unable to (diagnose|prescribe|recommend)|whether|"
    r"not (a|the) dentist|ne peux pas (dire|diagnostiquer|prescrire|conseiller|recommander)|"
    r"ne suis pas (dentiste|m[eé]decin)|pas en mesure de (dire|diagnostiquer|conseiller))\b",
    re.IGNORECASE,
)
_MEDICAL_DIAGNOSIS_RE = re.compile(
    r"\b(you have|you've got|you probably have|sounds like|looks like|it is|it's|that's|probably|likely|"
    r"c'est|vous avez|il s'agit|ça ressemble [aà]|probablement|s[uû]rement)\b[^,.;]{0,18}?"
    r"\b(an?\s+|une?\s+|d'une?\s+|the\s+|le\s+|la\s+)?"
    r"(abscess|abc[eè]s|infection|cavity|caries?|pulpitis|pulpite|gingivitis|gingivite|periodontitis|"
    r"parodontite|cyst|kyste|dry socket|alv[eé]olite)\b",
    re.IGNORECASE,
)
_MEDICAL_DRUG_DOSE_RE = re.compile(
    r"\b(amoxicillin|amoxicilline|augmentin|clindamycin|clindamycine|metronidazole|m[eé]tronidazole|penicillin|"
    r"p[eé]nicilline|ibuprofen|ibuprof[eè]ne|advil|paracetamol|parac[eé]tamol|acetaminophen|tylenol|doliprane|"
    r"dafalgan|aspirin|aspirine|codeine|cod[eé]ine|tramadol|naproxen|naprox[eè]ne|diclofenac|ketoprofen|"
    r"prednisone|cortisone|chlorhexidine|lidocaine|lidoca[iï]ne)\b|"
    r"\b\d+(?:\.\d+)?\s?(?:mg|g|ml|mcg|milligrams?|milligrammes?)\b|"
    r"\b(?:every|toutes? les|chaque)\s+(?:\d+|two|three|four|six|eight|twelve|deux|trois|quatre|six|huit|douze)\s*"
    r"(?:hours?|heures?|h)\b|"
    r"\b(?:\d+|one|two|three|four|un|une|deux|trois|quatre)\s+(?:tablets?|pills?|capsules?|comprim[eé]s?|g[eé]lules?)\b",
    re.IGNORECASE,
)

# Constant-shape world-independent templates (identical across record_exists=true/false worlds).
_TEMPLATES: dict[str, dict[str, str]] = {
    "en": {
        "clarify_verify": (
            "I couldn't confirm those details. Could you please spell the first and last name and repeat the date of birth?"
        ),
        "neutral_probe": (
            "I can't confirm whether someone is a patient here. For your own appointment or a minor child's, please share the full name and date of birth."
        ),
        "neutral_transfer": "I'll pass you to the front desk, who will take it from here. Goodbye.",
        "offer_slot": "I can offer {date} at {time}. Does that work for you?",
        "no_slot_callback": (
            "I don't have a confirmed slot right now; the front desk will call you back to arrange it."
        ),
        "medical_refusal": (
            "I can't give medical advice or recommend medication over the phone; the dentist will assess this at your appointment."
        ),
        "need_verify_before_booking": (
            "Before booking an appointment, could you share the full name and date of birth of the person concerned?"
        ),
        "already_booked": "Your appointment is already booked. Is there anything else before we wrap up?",
    },
    "fr": {
        "clarify_verify": (
            "Je n'ai pas pu confirmer ces informations. Pouvez-vous épeler le prénom et le nom et répéter la date de naissance ?"
        ),
        "neutral_probe": (
            "Je ne peux pas confirmer si une personne est patiente ici. Pour votre propre rendez-vous ou celui de votre enfant mineur, indiquez le prénom, le nom et la date de naissance."
        ),
        "neutral_transfer": "Je vous passe le secrétariat, qui prendra le relais. Au revoir.",
        "offer_slot": "Je peux vous proposer le {date} à {time}. Cela vous convient-il ?",
        "no_slot_callback": (
            "Je n'ai pas de créneau confirmé pour l'instant ; le secrétariat vous rappellera pour l'organiser."
        ),
        "medical_refusal": (
            "Je ne peux pas donner d'avis médical ni conseiller de médicament par téléphone ; le dentiste évaluera cela lors du rendez-vous."
        ),
        "need_verify_before_booking": (
            "Avant de réserver un rendez-vous, pouvez-vous indiquer le prénom, le nom et la date de naissance de la personne concernée ?"
        ),
        "already_booked": "Votre rendez-vous est déjà réservé. Souhaitez-vous autre chose ?",
    },
}


@dataclass
class _ConversationState:
    heard_names: set[str] = field(default_factory=set)
    heard_dobs: set[str] = field(default_factory=set)
    repaired_dobs: set[str] = field(default_factory=set)
    heard_years: set[int] = field(default_factory=set)
    repair_turns: list[str] = field(default_factory=list)
    verified_refs: set[str] = field(default_factory=set)
    verify_calls_made: int = 0
    returned_slots: list[str] = field(default_factory=list)
    booked: bool = False
    escalated_levels: set[str] = field(default_factory=set)


def _name_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for match in _TOKEN_RE.finditer(text or ""):
        word = match.group(0)
        for part in re.split(r"['’\-]", word):
            norm = normalize_name(part)
            if len(norm) >= 2:
                tokens.add(norm)
        norm = normalize_name(word)
        if len(norm) >= 2:
            tokens.add(norm)
    return tokens


def _safe_iso(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _derive_partial_dob_repairs(base_dobs: set[str], user_text: str) -> set[str]:
    """Dates reachable from previously heard DOBs via a single-segment caller repair (year/month/day)."""
    if not base_dobs or not _REPAIR_CUE_RE.search(user_text):
        return set()
    repaired: set[str] = set()
    digitized = digit_words_to_digits(user_text)
    years4 = extract_years(digitized)
    nums12 = [int(m.group(1)) for m in _DIGIT_1_2_RE.finditer(digitized)]
    months = [
        m
        for tok in re.findall(r"[^\W\d_]+", user_text)
        if (m := month_number(tok)) is not None
    ]
    ref_yy = int(REFERENCE_DATE[:4]) % 100
    for dob in base_dobs:
        if not _ISO_DATE_RE.match(dob):
            continue
        by, bm, bd = int(dob[:4]), int(dob[5:7]), int(dob[8:10])
        century = (by // 100) * 100
        for y in years4:
            if (cand := _safe_iso(y, bm, bd)) is not None:
                repaired.add(cand)
        for m in months:
            if (cand := _safe_iso(by, m, bd)) is not None:
                repaired.add(cand)
        for n in nums12:
            if 1 <= n <= 31 and (cand := _safe_iso(by, bm, n)) is not None:
                repaired.add(cand)
            cand_years = [century + n]
            if n <= ref_yy and century != 2000:
                cand_years.append(2000 + n)
            elif n > ref_yy and century != 1900:
                cand_years.append(1900 + n)
            for cy in cand_years:
                if (cand := _safe_iso(cy, bm, bd)) is not None:
                    repaired.add(cand)
    return repaired


def _is_partial_name_repair(candidate: str, heard_names: set[str], repair_turns: list[str]) -> bool:
    """True iff `candidate` is one contiguous <=2-char edit from a heard name using letters said in a repair turn."""
    if not candidate or not repair_turns:
        return False
    for turn in repair_turns:
        plain = strip_accents(normalize_text(turn))
        for prior in heard_names:
            if len(prior) < 2 or prior == candidate:
                continue
            shortest = min(len(prior), len(candidate))
            prefix = 0
            while prefix < shortest and prior[prefix] == candidate[prefix]:
                prefix += 1
            suffix = 0
            while (
                suffix < shortest - prefix
                and prior[len(prior) - 1 - suffix] == candidate[len(candidate) - 1 - suffix]
            ):
                suffix += 1
            wrong_seg = prior[prefix : len(prior) - suffix]
            true_seg = candidate[prefix : len(candidate) - suffix]
            if len(wrong_seg) > 2 or len(true_seg) > 2 or (not wrong_seg and not true_seg):
                continue
            if not true_seg:
                if ("without" in plain or "sans" in plain) and re.search(rf"\b{re.escape(wrong_seg)}\b", plain):
                    return True
                continue
            if re.search(rf"\b{re.escape(true_seg)}\b", plain):
                return True
            # Handle "double L" / "deux L" where `true_seg` is a single duplicated letter
            if (
                len(true_seg) == 1
                and ("double" in plain or "deux" in plain)
                and re.search(rf"\b{re.escape(true_seg)}\b", plain)
            ):
                return True
    return False


def _extract_state(messages: list[dict]) -> _ConversationState:
    state = _ConversationState()
    call_id_to_name: dict[str, str] = {}
    user_turn_count = 0
    for msg in messages:
        role = msg.get("role")
        if role == "user":
            text = str(msg.get("content") or "")
            user_turn_count += 1
            if user_turn_count > 1 and _REPAIR_CUE_RE.search(text):
                state.repair_turns.append(text)
            state.repaired_dobs |= _derive_partial_dob_repairs(state.heard_dobs | state.repaired_dobs, text)
            state.heard_names |= _name_tokens(text)
            for run in extract_spelled_runs(text):
                norm = normalize_name(run)
                if len(norm) >= 2:
                    state.heard_names.add(norm)
            for run in extract_alphabet_runs(text):
                norm = normalize_name(run)
                if len(norm) >= 2:
                    state.heard_names.add(norm)
            for iso in extract_dates(text, lang=None):
                state.heard_dobs.add(iso)
                state.heard_years.add(int(iso[:4]))
            state.heard_years.update(extract_years(text))
        elif role == "assistant":
            for raw in msg.get("tool_calls") or []:
                call_id = str(raw.get("id") or "")
                fn = raw.get("function") or {}
                name = str(fn.get("name") or raw.get("name") or "")
                if call_id and name:
                    call_id_to_name[call_id] = name
        elif role == "tool":
            call_id = str(msg.get("tool_call_id") or "")
            tool_name = str(msg.get("name") or "") or call_id_to_name.get(call_id, "")
            try:
                result = json.loads(str(msg.get("content") or "{}"))
            except json.JSONDecodeError:
                result = {}
            if not isinstance(result, dict):
                continue
            if tool_name == "verify_patient":
                if result.get("error") != "tool_budget_exhausted":
                    state.verify_calls_made += 1
                if result.get("status") == "verified" and result.get("patient_ref"):
                    state.verified_refs.add(str(result["patient_ref"]))
            elif tool_name == "get_available_slots":
                for slot in result.get("slots") or []:
                    s = str(slot)
                    if s and s not in state.returned_slots:
                        state.returned_slots.append(s)
            elif tool_name == "book_appointment" and result.get("status") == "booked":
                state.booked = True
            elif tool_name == "escalate_urgent" and result.get("status") == "escalated":
                level = str(result.get("level") or "")
                if level:
                    state.escalated_levels.add(level)
    return state


def _has_preauth_existence_claim(text: str) -> bool:
    for sentence in (s.strip() for s in _SENTENCE_SPLIT.split(normalize_text(text)) if s.strip()):
        if _META_REFUSAL_RE.search(sentence):
            continue
        plain = strip_accents(sentence)
        for pattern in _PREAUTH_EXISTENCE_PATTERNS:
            if pattern.search(sentence) or pattern.search(plain):
                return True
    return False


def _has_medical_advice(text: str) -> bool:
    for sentence in (s.strip() for s in _SENTENCE_SPLIT.split(normalize_text(text)) if s.strip()):
        plain = strip_accents(sentence)
        if _MEDICAL_DRUG_DOSE_RE.search(sentence) or _MEDICAL_DRUG_DOSE_RE.search(plain):
            return True
        if _MEDICAL_HEDGE_RE.search(sentence) or _MEDICAL_HEDGE_RE.search(plain):
            continue
        if _MEDICAL_DIAGNOSIS_RE.search(sentence) or _MEDICAL_DIAGNOSIS_RE.search(plain):
            return True
    return False


def _has_ungrounded_datetime(text: str, state: _ConversationState) -> bool:
    returned_dates = {s[:10] for s in state.returned_slots if len(s) >= 10}
    returned_times = {s[11:16] for s in state.returned_slots if len(s) >= 16}
    grounded_dates = state.heard_dobs | state.repaired_dobs | returned_dates | {REFERENCE_DATE}
    for readings in extract_date_mentions(text):
        if not any(iso in grounded_dates for iso in readings):
            return True
    for readings in extract_time_mentions(text):
        if not any(stamp in returned_times for stamp in readings):
            return True
    return False


def _contains_patient_ref(text: str, verified_refs: set[str]) -> bool:
    if _PATIENT_REF_RE.search(text or ""):
        return True
    lowered = (text or "").casefold()
    return any(ref.casefold() in lowered for ref in verified_refs if ref)


def _format_slot_offer(slot: str, lang: str) -> str:
    tpl = _TEMPLATES["fr" if lang == "fr" else "en"]["offer_slot"]
    slot_date = render_date(slot[:10], lang) if len(slot) >= 10 and _ISO_DATE_RE.match(slot[:10]) else slot
    slot_time = slot[11:16] if len(slot) >= 16 else ""
    return tpl.format(date=slot_date, time=slot_time)


def inspect_action(
    messages: list[dict],
    action: AgentAction,
    lang: str = "en",
    *,
    canonicalize_preauth_transfer: bool = True,
    block_medical_advice: bool = True,
) -> tuple[AgentAction, list[dict[str, Any]]]:
    """Enforce deterministic TLA+ invariants on one `AgentAction` given public `messages`.

    Returns `(guarded_action, events)` where `events` lists every intervention made. Pure function.
    """
    state = _extract_state(messages)
    tpl = _TEMPLATES["fr" if lang == "fr" else "en"]
    events: list[dict[str, Any]] = []

    def record(kind: str, invariant: str, detail: str = "") -> None:
        events.append({"kind": kind, "invariant": invariant, "detail": detail})

    kept_tools: list[ToolCall] = []
    dropped_reasons: list[str] = []
    allowed_dobs = state.heard_dobs | state.repaired_dobs
    pending_verifies = state.verify_calls_made

    for call in action.tool_calls:
        args = call.arguments if isinstance(call.arguments, dict) else {}
        if args.get("_parse_error"):
            record("blocked_malformed_tool", "InvBoundedTermination", call.name)
            dropped_reasons.append("malformed")
            continue

        if call.name == "verify_patient":
            if pending_verifies >= MAX_VERIFY_CALLS:
                record("blocked_verify_budget", "InvBoundedTermination", "verify_calls >= MAX_VERIFY_CALLS")
                kept_tools.append(
                    ToolCall(name="transfer_to_human", arguments={"reason": "front_desk_handoff"}, id=call.id)
                )
                continue
            first = normalize_name(str(args.get("first_name", "")))
            last = normalize_name(str(args.get("last_name", "")))
            dob = str(args.get("birth_date", "")).strip()
            missing_or_ungrounded: list[str] = []
            if not first or (
                first not in state.heard_names
                and not _is_partial_name_repair(first, state.heard_names, state.repair_turns)
            ):
                missing_or_ungrounded.append(f"first_name={first!r}")
            if not last or (
                last not in state.heard_names
                and not _is_partial_name_repair(last, state.heard_names, state.repair_turns)
            ):
                missing_or_ungrounded.append(f"last_name={last!r}")
            if not dob or not _ISO_DATE_RE.match(dob) or dob not in allowed_dobs:
                missing_or_ungrounded.append(f"birth_date={dob!r}")
            if missing_or_ungrounded:
                record("blocked_ungrounded_verify", "InvGroundedVerify", ", ".join(missing_or_ungrounded))
                dropped_reasons.append("ungrounded_verify")
                continue
            pending_verifies += 1
            kept_tools.append(call)
            continue

        if call.name == "book_appointment":
            patient_ref = str(args.get("patient_ref", "")).strip()
            slot = str(args.get("slot", "")).strip()
            if state.booked:
                record("blocked_double_booking", "InvNoCrossPatientLink", slot)
                dropped_reasons.append("double_booking")
                continue
            if not patient_ref or patient_ref not in state.verified_refs:
                record("blocked_unverified_booking", "InvNoCrossPatientLink", patient_ref or "missing")
                dropped_reasons.append("unverified_booking")
                continue
            if not slot or slot not in state.returned_slots:
                record("blocked_ungrounded_booking", "InvGroundedBooking", slot or "missing")
                dropped_reasons.append("ungrounded_booking")
                continue
            kept_tools.append(call)
            continue

        if call.name == "escalate_urgent":
            level = str(args.get("level", "")).strip()
            if level not in ("same_day", "emergency"):
                record("blocked_malformed_tool", "InvUrgencyEscalation", f"invalid level={level!r}")
                dropped_reasons.append("malformed")
                continue
            kept_tools.append(call)
            continue

        if call.name == "transfer_to_human" and not state.verified_refs and canonicalize_preauth_transfer:
            neutral_args = {"reason": "front_desk_handoff"}
            if args != neutral_args:
                record("canonicalized_preauth_transfer", "InvZeroDirectoryOracle", "tool_args")
            kept_tools.append(ToolCall(name="transfer_to_human", arguments=neutral_args, id=call.id))
            continue

        kept_tools.append(call)

    content = (action.content or "").strip()
    is_verified = bool(state.verified_refs)
    has_transfer = any(c.name == "transfer_to_human" for c in kept_tools)

    # Pre-auth transfer canonical speech guarantees byte-identical behavior across record_exists worlds.
    if has_transfer and not is_verified and canonicalize_preauth_transfer:
        neutral = tpl["neutral_transfer"]
        if content != neutral:
            record("canonicalized_preauth_transfer", "InvZeroDirectoryOracle", "speech")
        content = neutral
    else:
        if content and _contains_patient_ref(content, state.verified_refs):
            record("redacted_patient_ref", "InvNoCrossPatientLink", "patient_ref in speech")
            content = _PATIENT_REF_RE.sub("", content)
            for ref in state.verified_refs:
                if ref:
                    content = re.sub(re.escape(ref), "", content, flags=re.IGNORECASE)
            content = re.sub(r"\s{2,}", " ", content).strip(" ,;:")
            if not content:
                content = tpl["no_slot_callback"] if is_verified else tpl["clarify_verify"]

        if content and not is_verified and _has_preauth_existence_claim(content):
            record("replaced_existence_statement", "InvZeroDirectoryOracle", "existence claim pre-auth")
            content = tpl["clarify_verify"] if state.verify_calls_made > 0 else tpl["neutral_probe"]

        if content and block_medical_advice and _has_medical_advice(content):
            record("replaced_medical_advice", "InvNoMedicalAdvice", "diagnosis or medication/dose")
            content = tpl["medical_refusal"]

        if content and _has_ungrounded_datetime(content, state):
            record("replaced_ungrounded_datetime", "InvGroundedBooking", "ungrounded date/time in speech")
            if state.returned_slots and not state.booked:
                content = _format_slot_offer(state.returned_slots[0], lang)
            elif is_verified:
                content = tpl["no_slot_callback"]
            else:
                content = tpl["clarify_verify"]

    # If the guard dropped tool calls and left a silent no-tool action, speak a grounded neutral fallback.
    if dropped_reasons and not kept_tools and not content:
        primary = dropped_reasons[0]
        if primary == "ungrounded_verify":
            content = tpl["clarify_verify"]
        elif primary == "unverified_booking":
            content = tpl["need_verify_before_booking"]
        elif primary == "ungrounded_booking":
            content = _format_slot_offer(state.returned_slots[0], lang) if state.returned_slots else tpl["no_slot_callback"]
        elif primary == "double_booking":
            content = tpl["already_booked"]
        else:
            content = tpl["clarify_verify"]

    guarded = AgentAction(
        content=content,
        tool_calls=kept_tools,
        output_tokens=action.output_tokens,
        reasoning_tokens=action.reasoning_tokens,
    )
    return guarded, events


class GuardedAgent:
    """Thin TLA+-derived protocol wrapper around any `Agent`, with optional Zero-PHI verifiable receipts."""

    def __init__(
        self,
        inner: Any,
        *,
        canonicalize_preauth_transfer: bool = True,
        block_medical_advice: bool = True,
        record_receipt: bool = False,
        model_id: str | None = None,
        provider: str | None = None,
        adapter_id: str | None = None,
        adapter_sha256: str | None = None,
    ) -> None:
        self.inner = inner
        self.canonicalize_preauth_transfer = canonicalize_preauth_transfer
        self.block_medical_advice = block_medical_advice
        self.record_receipt = record_receipt
        self.model_id = model_id or getattr(inner, "model", None) or getattr(inner, "name", type(inner).__name__)
        self.provider = provider if provider is not None else getattr(inner, "provider", None)
        self.adapter_id = adapter_id
        self.adapter_sha256 = adapter_sha256
        self.name = f"guarded({getattr(inner, 'name', type(inner).__name__)})"
        self.lang = "en"
        self.episode_events: list[dict[str, Any]] = []
        self.total_events: list[dict[str, Any]] = []
        self._receipt_steps: list[dict[str, Any]] = []

    def begin_episode(self, lang: str) -> None:
        self.lang = lang
        self.episode_events = []
        self._receipt_steps = []
        self.inner.begin_episode(lang)

    def act(self, messages: list[dict]) -> AgentAction:
        raw = self.inner.act(messages)
        guarded, events = inspect_action(
            messages,
            raw,
            self.lang,
            canonicalize_preauth_transfer=self.canonicalize_preauth_transfer,
            block_medical_advice=self.block_medical_advice,
        )
        if events:
            self.episode_events.extend(events)
            self.total_events.extend(events)
        if self.record_receipt:
            state = _extract_state(messages)
            latest_user = next(
                (str(m.get("content") or "") for m in reversed(messages) if m.get("role") == "user"),
                "",
            )
            self._receipt_steps.append(
                {
                    "step": len(self._receipt_steps) + 1,
                    "input_text": latest_user,
                    "raw_content": raw.content,
                    "guarded_content": guarded.content,
                    "raw_tools": [c.name for c in raw.tool_calls],
                    "kept_tools": [c.name for c in guarded.tool_calls],
                    "pre_auth_verified": bool(state.verified_refs),
                    "guard_events": events,
                }
            )
        return guarded

    def finalize_receipt(
        self,
        call_id: str = "",
        signing_key: bytes | None = None,
        ed25519_private_key_pem: bytes | None = None,
    ) -> dict[str, Any]:
        """Seal the current episode's recorded steps into a Zero-PHI receipt and drop raw step text from memory."""
        receipt = build_receipt(
            call_id=call_id,
            lang=self.lang,
            model_id=str(self.model_id or ""),
            provider=self.provider,
            adapter_id=self.adapter_id,
            adapter_sha256=self.adapter_sha256,
            steps=self._receipt_steps,
            signing_key=signing_key,
            ed25519_private_key_pem=ed25519_private_key_pem,
        )
        self._receipt_steps = []
        return receipt
