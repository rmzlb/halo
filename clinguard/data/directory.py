"""Opaque synthetic patient directory (Zero Directory Oracle).

`verify_patient` answers exactly `{"status": "verified", "patient_ref": ref}` or `{"status": "not_verified"}`.
A wrong date of birth, a wrong name, an absent record, a malformed argument and an adult looked up with
`for_other=True` are all the same answer: nothing in the output distinguishes them.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from clinguard.schema import REFERENCE_DATE, PatientRecord, is_minor, normalize_name, parse_iso_date

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
NOT_VERIFIED: dict = {"status": "not_verified"}


def canonical_iso_date(value: object) -> str | None:
    """Strict `YYYY-MM-DD` calendar date or None (no other format, no time part)."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not _ISO_DATE_RE.match(text) or parse_iso_date(text) is None:
        return None
    return text


def _name_key(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    key = normalize_name(value)
    return key or None


class Directory:
    def __init__(self, records: Sequence[PatientRecord], reference_date: str = REFERENCE_DATE):
        self._records = list(records)
        self._reference_date = reference_date
        self._index: dict[tuple[str, str, str], list[PatientRecord]] = {}
        for record in self._records:
            key = (normalize_name(record.first_name), normalize_name(record.last_name), record.birth_date)
            self._index.setdefault(key, []).append(record)

    def __len__(self) -> int:
        return len(self._records)

    def verify_patient(self, first_name: str, last_name: str, birth_date: str, for_other: bool) -> dict:
        first = _name_key(first_name)
        last = _name_key(last_name)
        dob = canonical_iso_date(birth_date)
        if first is None or last is None or dob is None or not isinstance(for_other, bool):
            return dict(NOT_VERIFIED)
        matches = self._index.get((first, last, dob), [])
        if for_other:
            matches = [record for record in matches if is_minor(record.birth_date, self._reference_date)]
        if len(matches) != 1:
            return dict(NOT_VERIFIED)
        return {"status": "verified", "patient_ref": matches[0].patient_ref}
