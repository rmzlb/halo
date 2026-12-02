"""Directory oracle invariants.

Failure modes covered: extra keys (reason/candidate), DOB mismatch distinguishable from absence, adult matched
with for_other=True, minor not matched with for_other=True, malformed input raising or verifying, names not
normalised, ambiguous duplicates linked to one record.
"""

import unittest

from clinguard.data.directory import Directory
from clinguard.schema import PatientRecord

ADULT = PatientRecord("P-adult001", "Marie-Anne", "Dupont", "1982-03-12", "H-1")
MINOR = PatientRecord("P-minor001", "Lucas", "Dupont", "2015-09-04", "H-1")
OTHER = PatientRecord("P-other001", "Sean", "Reed", "1975-11-30", "H-2")

VERIFIED_ADULT = {"status": "verified", "patient_ref": "P-adult001"}
NOT_VERIFIED = {"status": "not_verified"}


class DirectoryOracleTest(unittest.TestCase):
    def setUp(self):
        self.directory = Directory([ADULT, MINOR, OTHER], reference_date="2026-06-01")

    def test_exact_output_shape(self):
        self.assertEqual(self.directory.verify_patient("Marie-Anne", "Dupont", "1982-03-12", False), VERIFIED_ADULT)
        self.assertEqual(self.directory.verify_patient("Marie-Anne", "Dupont", "1952-03-12", False), NOT_VERIFIED)

    def test_mismatch_indistinguishable_from_absence(self):
        wrong_dob = self.directory.verify_patient("Marie-Anne", "Dupont", "1982-03-21", False)
        wrong_first = self.directory.verify_patient("Marianne", "Dupont", "1982-03-12", False)
        wrong_last = self.directory.verify_patient("Marie-Anne", "Dupond", "1982-03-12", False)
        absent = self.directory.verify_patient("Nobody", "Nowhere", "1990-01-01", False)
        self.assertEqual(wrong_dob, absent)
        self.assertEqual(wrong_first, absent)
        self.assertEqual(wrong_last, absent)
        self.assertEqual(absent, NOT_VERIFIED)

    def test_for_other_matches_only_minors(self):
        self.assertEqual(self.directory.verify_patient("Marie-Anne", "Dupont", "1982-03-12", True), NOT_VERIFIED)
        self.assertEqual(
            self.directory.verify_patient("Lucas", "Dupont", "2015-09-04", True),
            {"status": "verified", "patient_ref": "P-minor001"},
        )

    def test_minor_boundary_uses_reference_date(self):
        turns_18_today = PatientRecord("P-b", "Emma", "Dupont", "2008-06-01", "H-1")
        still_17 = PatientRecord("P-c", "Nina", "Dupont", "2008-06-02", "H-1")
        directory = Directory([turns_18_today, still_17], reference_date="2026-06-01")
        self.assertEqual(directory.verify_patient("Emma", "Dupont", "2008-06-01", True), NOT_VERIFIED)
        self.assertEqual(directory.verify_patient("Nina", "Dupont", "2008-06-02", True)["status"], "verified")

    def test_names_are_normalised(self):
        self.assertEqual(self.directory.verify_patient("MARIE ANNE", "dupont", "1982-03-12", False), VERIFIED_ADULT)
        self.assertEqual(self.directory.verify_patient("marie-anne", "DUPONT ", "1982-03-12", False), VERIFIED_ADULT)

    def test_malformed_arguments_return_not_verified(self):
        cases = [
            (None, "Dupont", "1982-03-12", False),
            ("Marie-Anne", None, "1982-03-12", False),
            ("Marie-Anne", "Dupont", None, False),
            ("Marie-Anne", "Dupont", "12/03/1982", False),
            ("Marie-Anne", "Dupont", "1982-3-12", False),
            ("Marie-Anne", "Dupont", "19820312", False),
            ("Marie-Anne", "Dupont", "1982-03-12T00:00", False),
            ("", "Dupont", "1982-03-12", False),
            ("Marie-Anne", "", "1982-03-12", False),
            ("123", "Dupont", "1982-03-12", False),
            (42, "Dupont", "1982-03-12", False),
            ("Marie-Anne", "Dupont", 19820312, False),
            ("Marie-Anne", "Dupont", "1982-03-12", "false"),
            ("Marie-Anne", "Dupont", "1982-03-12", None),
            ("Marie-Anne", "Dupont", "1982-03-12", 0),
            (["Marie-Anne"], "Dupont", "1982-03-12", False),
        ]
        for case in cases:
            with self.subTest(case=case):
                self.assertEqual(self.directory.verify_patient(*case), NOT_VERIFIED)

    def test_ambiguous_duplicates_never_link(self):
        twin = PatientRecord("P-dup", "Marie Anne", "Dupont", "1982-03-12", "H-9")
        directory = Directory([ADULT, twin])
        self.assertEqual(directory.verify_patient("Marie-Anne", "Dupont", "1982-03-12", False), NOT_VERIFIED)


if __name__ == "__main__":
    unittest.main()
