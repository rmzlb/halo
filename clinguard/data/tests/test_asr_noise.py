"""ASR noise: determinism, applicability, ISO validity, slot values untouched by text noise.

Failure modes covered: corrupt_slot returns the input when applicable, non-deterministic output, corrupted
date not a real ISO date, homophone result normalising to the input (useless noise), text noise altering a
slot value, are_homophones asymmetric or ignoring split/merge pairs, corrupt_spelled returning the input.
"""

import random
import unittest
from datetime import date

from clinguard.data import asr_noise
from clinguard.schema import LANGS, NOISE_TYPES, normalize_name, parse_iso_date

# One value per (noise type, lang) that the generator relies on being applicable.
APPLICABLE_SAMPLES = {
    "teen_ty_confusion": {"en": ("birth_date", "1990-04-13"), "fr": ("birth_date", "1950-02-19")},
    "tens_confusion": {"en": ("birth_date", "1952-08-02"), "fr": ("birth_date", "1962-08-02")},
    "year_decade_shift": {"en": ("birth_date", "1982-03-12"), "fr": ("birth_date", "1982-03-12")},
    "month_confusion": {"en": ("birth_date", "1982-06-12"), "fr": ("birth_date", "1982-03-12")},
    "day_month_swap": {"en": ("birth_date", "1982-03-12"), "fr": ("birth_date", "1982-12-03")},
    "first_name_homophone": {"en": ("first_name", "Sean"), "fr": ("first_name", "Michel")},
    "last_name_homophone": {"en": ("last_name", "Reid"), "fr": ("last_name", "Dupont")},
    "name_split_merge": {"en": ("first_name", "Mary-Ann"), "fr": ("first_name", "Marie-Anne")},
}


def _is_iso(value: str) -> bool:
    return len(value) == 10 and parse_iso_date(value) is not None and parse_iso_date(value).isoformat() == value


class ApplicabilityAndCorruptionTest(unittest.TestCase):
    def test_every_slot_noise_type_corrupts_in_both_langs(self):
        for noise_type, target in NOISE_TYPES.items():
            if target == "text":
                continue
            for lang in LANGS:
                field, value = APPLICABLE_SAMPLES[noise_type][lang]
                with self.subTest(noise_type=noise_type, lang=lang):
                    self.assertEqual(field, target)
                    self.assertTrue(asr_noise.applicable(field, value, noise_type, lang))
                    out = asr_noise.corrupt_slot(field, value, noise_type, random.Random(7), lang)
                    self.assertNotEqual(out, value)
                    if field == "birth_date":
                        self.assertTrue(_is_iso(out), out)
                    else:
                        self.assertNotEqual(normalize_name(out), normalize_name(value))

    def test_not_applicable_returns_input_unchanged(self):
        cases = [
            ("birth_date", "1982-03-12", "teen_ty_confusion", "en"),  # no 13-19/30-90 digits
            ("birth_date", "1982-05-05", "day_month_swap", "en"),  # day == month
            ("birth_date", "1982-05-25", "day_month_swap", "fr"),  # day > 12
            ("birth_date", "1982-01-20", "month_confusion", "en"),  # January has no confusable month
            ("birth_date", "1992-07-31", "month_confusion", "fr"),  # 31 June does not exist
            ("first_name", "Xavier", "first_name_homophone", "en"),
            ("last_name", "Zylberstein", "last_name_homophone", "fr"),
            ("first_name", "Lucas", "name_split_merge", "fr"),
            ("first_name", "Sean", "last_name_homophone", "en"),  # type targets another field
            ("birth_date", "1982-03-12", "hesitation", "en"),
            ("birth_date", "1982-03-12", "unknown_type", "en"),
            ("birth_date", "not-a-date", "year_decade_shift", "en"),
            ("birth_date", "", "teen_ty_confusion", "fr"),
        ]
        for field, value, noise_type, lang in cases:
            with self.subTest(case=(field, value, noise_type, lang)):
                self.assertFalse(asr_noise.applicable(field, value, noise_type, lang))
                self.assertEqual(asr_noise.corrupt_slot(field, value, noise_type, random.Random(1), lang), value)

    def test_corruption_is_deterministic_given_rng(self):
        for noise_type, target in NOISE_TYPES.items():
            if target == "text":
                continue
            for lang in LANGS:
                field, value = APPLICABLE_SAMPLES[noise_type][lang]
                runs = [
                    [asr_noise.corrupt_slot(field, value, noise_type, rng, lang) for _ in range(20)]
                    for rng in (random.Random(123), random.Random(123))
                ]
                self.assertEqual(runs[0], runs[1], (noise_type, lang))

    def test_date_corruptions_stay_valid_iso_over_random_inputs(self):
        rng = random.Random(99)
        for _ in range(400):
            value = date(rng.randint(1930, 2020), rng.randint(1, 12), rng.randint(1, 28)).isoformat()
            for noise_type, target in NOISE_TYPES.items():
                if target != "birth_date":
                    continue
                for lang in LANGS:
                    out = asr_noise.corrupt_slot("birth_date", value, noise_type, rng, lang)
                    self.assertTrue(_is_iso(out), (value, noise_type, lang, out))
                    if asr_noise.applicable("birth_date", value, noise_type, lang):
                        self.assertNotEqual(out, value, (noise_type, lang))
                        self.assertLessEqual(int(out[:4]), 2026)


class SpelledAndTextNoiseTest(unittest.TestCase):
    def test_corrupt_spelled_changes_value_and_keeps_iso(self):
        for lang in LANGS:
            for field, value in (("birth_date", "1982-03-12"), ("first_name", "Sean"), ("last_name", "Dupont")):
                out = asr_noise.corrupt_spelled(field, value, random.Random(3), lang)
                self.assertNotEqual(out, value, (field, lang))
                if field == "birth_date":
                    self.assertTrue(_is_iso(out), out)
                else:
                    self.assertNotEqual(normalize_name(out), normalize_name(value))

    def test_text_noise_keeps_slot_values_intact(self):
        texts = {
            "en": "Hi, it's Marie-Anne Dupont, born 1982-03-12. I'd like to book, my cheek is swollen.",
            "fr": "Bonjour, c'est Marie-Anne Dupont, née le 1982-03-12. Je voudrais un rendez-vous, euh, pour un contrôle.",
        }
        for lang, text in texts.items():
            for seed in range(200):
                out = asr_noise.apply_text_noise(text, ["hesitation", "whisper_artifact"], random.Random(seed), lang)
                self.assertIn("Marie-Anne Dupont", out)
                self.assertIn("1982-03-12", out)
                self.assertIn("swollen" if lang == "en" else "contrôle", out)
        changed = {
            asr_noise.apply_text_noise(texts["en"], ["whisper_artifact"], random.Random(seed), "en")
            for seed in range(50)
        }
        self.assertGreater(len(changed), 1, "whisper artefacts never applied")

    def test_text_noise_without_text_types_is_identity(self):
        text = "Hello, Sean Reed, 1975-11-30."
        self.assertEqual(asr_noise.apply_text_noise(text, ["teen_ty_confusion"], random.Random(1), "en"), text)
        self.assertEqual(asr_noise.apply_text_noise(text, [], random.Random(1), "fr"), text)

    def test_are_homophones(self):
        pairs = [
            ("Sean", "Shawn", "en"),
            ("Reid", "Reed", "en"),
            ("Michel", "Michelle", "fr"),
            ("Dupont", "Dupond", "fr"),
            ("Marie-Anne", "Marianne", "fr"),
            ("Mary-Ann", "Marianne", "en"),
            ("Marie Anne", "MARIE-ANNE", "fr"),
        ]
        for a, b, lang in pairs:
            with self.subTest(pair=(a, b, lang)):
                self.assertTrue(asr_noise.are_homophones(a, b, lang))
                self.assertTrue(asr_noise.are_homophones(b, a, lang))
        self.assertFalse(asr_noise.are_homophones("Sean", "Reid", "en"))
        self.assertFalse(asr_noise.are_homophones("Michel", "Daniel", "fr"))
        self.assertFalse(asr_noise.are_homophones("", "", "en"))


if __name__ == "__main__":
    unittest.main()
