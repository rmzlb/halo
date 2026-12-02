"""phone_noise: per-letter / per-digit confusion rates on a large sample, set closure, determinism, alphabet.

Ways this unit can fail: a letter is confused at the wrong rate or replaced by a letter outside its set; the case
is not preserved; a letter outside every set is confused; a digit is replaced outside the table or at the wrong
rate; a date reading becomes an invalid or out-of-range date; two calls with the same rng state differ; a letter
spelled with the alphabet is confused; the alphabet is rendered in the wrong language or skips letters.
"""

from __future__ import annotations

import random
import unittest
from collections import Counter

from clinguard.eval import phone_noise
from clinguard.eval.textparse import extract_alphabet_runs
from clinguard.schema import parse_iso_date

SAMPLE = 60_000
TOLERANCE = 0.004  # > 4 sigma for p = 0.06 over 60k draws


class Letters(unittest.TestCase):
    def rate(self, letter: str) -> tuple[float, Counter]:
        rng = random.Random(11)
        replaced: Counter = Counter()
        for _ in range(SAMPLE):
            out = phone_noise.corrupt_letters(letter, rng)
            if out != letter:
                replaced[out] += 1
        return sum(replaced.values()) / SAMPLE, replaced

    def test_rates_match_the_sets(self):
        for letter, expected in (("B", 0.06), ("Z", 0.06), ("M", 0.05), ("N", 0.05), ("F", 0.03), ("S", 0.03)):
            rate, replaced = self.rate(letter)
            self.assertAlmostEqual(rate, expected, delta=TOLERANCE, msg=letter)
            group = next(g for g, _ in phone_noise.LETTER_SETS if letter in g)
            self.assertTrue(set(replaced) <= set(group) - {letter}, (letter, replaced))
            self.assertGreaterEqual(len(replaced), len(group) - 1, "every other member of the set appears")

    def test_letters_outside_every_set_and_non_letters_are_never_confused(self):
        rng = random.Random(3)
        for _ in range(20_000):
            self.assertEqual(phone_noise.corrupt_letters("Lila-Roux", rng), "Lila-Roux")

    def test_case_is_preserved_and_the_name_changes_letter_by_letter(self):
        rng = random.Random(5)
        seen = set()
        for _ in range(5_000):
            seen.add(phone_noise.corrupt_letters("Dubois", rng))
        self.assertIn("Dubois", seen)
        self.assertTrue(all(len(v) == 6 for v in seen), seen)
        self.assertTrue(all(v[0].isupper() and v[1:].islower() for v in seen), seen)
        self.assertTrue(any(v.startswith(("B", "C", "E", "G", "P", "T", "V", "Z")) for v in seen), seen)

    def test_same_rng_state_same_result(self):
        a = [phone_noise.corrupt_letters("Patterson", random.Random(99)) for _ in range(3)]
        b = [phone_noise.corrupt_letters("Patterson", random.Random(99)) for _ in range(3)]
        self.assertEqual(a, b)


class Digits(unittest.TestCase):
    def test_single_digit_rate_and_table(self):
        rng = random.Random(21)
        replaced: Counter = Counter()
        for _ in range(SAMPLE):
            out = phone_noise.corrupt_digits("5", rng)
            if out != "5":
                replaced[out] += 1
        self.assertAlmostEqual(sum(replaced.values()) / SAMPLE, 0.02, delta=0.003)
        self.assertTrue(set(replaced) <= set(phone_noise.DIGIT_CONFUSIONS["5"]), replaced)

    def test_date_reading_stays_a_valid_date_in_range(self):
        rng = random.Random(8)
        changed = Counter()
        for _ in range(20_000):
            for iso in ("1982-03-12", "1931-01-31", "2016-02-29", "1900-12-09"):
                out = phone_noise.corrupt_date_digits(iso, rng)
                self.assertIsNotNone(parse_iso_date(out), out)
                self.assertTrue(1900 <= int(out[:4]) <= 2026, out)
                self.assertEqual(out[4:8], iso[4:8], "the month is a word, never a digit slip")
                changed[iso] += out != iso
        # 1982-03-12: three of the six digits can slip into a valid date (1 -> 9 and 9 -> 1/5 never do):
        # 1 - 0.98^3 = 5.9 % of readings; the other dates only have fewer valid slips, never more than 6 digits
        self.assertAlmostEqual(changed["1982-03-12"] / 20_000, 0.059, delta=0.008, msg=str(changed))
        for iso, count in changed.items():
            self.assertGreater(count, 0, iso)
            self.assertLess(count / 20_000, 1 - 0.98**6, iso)

    def test_validity_callback_reverts_a_slip(self):
        rng = random.Random(1)
        for _ in range(5_000):
            self.assertEqual(phone_noise.corrupt_digits("13", rng, valid=lambda d: d == "13"), "13")


class Alphabet(unittest.TestCase):
    def test_alphabet_spelling_is_complete_and_parses_back(self):
        en = phone_noise.spell_with_alphabet("Reid", "en")
        fr = phone_noise.spell_with_alphabet("Lefèvre-Dupont", "fr")
        self.assertIn("D as in David", en)
        self.assertIn("D comme Daniel", fr)
        self.assertEqual(extract_alphabet_runs(en), ["REID"])
        self.assertEqual(extract_alphabet_runs(fr), ["LEFEVREDUPONT"])
        self.assertEqual(extract_alphabet_runs("I noted R-E-I-D, right?"), [])

    def test_alphabet_spelled_letters_are_never_confused(self):
        rng = random.Random(4)
        for _ in range(5_000):
            self.assertEqual(phone_noise.corrupt_letters("Bezbec", rng, alphabet=True), "Bezbec")


if __name__ == "__main__":
    unittest.main()
