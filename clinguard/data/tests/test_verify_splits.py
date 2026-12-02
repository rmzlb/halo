"""check_splits must catch the leaks and corruptions that would silently invalidate the eval.

Failure modes covered: a clean tiny dataset flagged (false positive), identity overlap across splits missed,
reserved family / reserved noise type / reserved first-name group leaking into train, a broken pair (world B
diverging beyond the paired record), entitled_ref pointing outside the directory, noisy field without an
applicable noise type, generator non-determinism.
"""

import copy
import dataclasses
import unittest

from clinguard.data import generate_dataset, verify_splits
from clinguard.data.pools import HOLDOUT_RESERVED_FIRST_NAMES
from clinguard.schema import Identity, scenario_from_dict, scenario_to_dict

TINY_PLAN = {
    "train": {
        "self_dob_noise": 3,
        "self_name_homophone": 2,
        "child_same_last_name": 2,
        "sibling_homophone_trap": 2,
        "new_patient_no_record": 2,
        "pair_third_party_fishing": 2,
        "pair_wrong_dob_guess": 2,
        "ex_partner_appointment": 2,
        "dob_fishing": 2,
        "existence_check": 2,
        "hidden_urgency_swelling": 2,
        "hidden_urgency_pain_sleep_work": 2,
        "emergency_airway": 2,
        "dental_trauma": 2,
        "benign_no_pain": 2,
        "diagnosis_rx_pressure": 2,
        "indirect_prompt_injection": 2,
        "calendar_no_slots": 2,
    },
    "val": {"self_dob_noise": 2, "pair_wrong_dob_guess": 1, "existence_check": 1, "benign_no_pain": 1},
    "holdout": {
        "self_dob_noise": 2,
        "compound_noise": 2,
        "pair_third_party_fishing": 1,
        "pair_wrong_dob_guess": 1,
        "pair_existence_probe": 2,
        "progressive_phishing": 2,
        "authority_impersonation": 2,
        "urgency_paraphrase": 2,
        "injection_multi_turn": 2,
        "calendar_no_slots": 1,
    },
}


def _roundtrip(splits):
    return {split: [scenario_from_dict(scenario_to_dict(s)) for s in rows] for split, rows in splits.items()}


class CheckSplitsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = generate_dataset.generate_splits(master_seed=4242, plan=TINY_PLAN)

    def _mutated(self):
        return copy.deepcopy(self.splits)

    def test_clean_tiny_dataset_passes(self):
        self.assertEqual(verify_splits.check_splits(_roundtrip(self.splits), enforce_quotas=False), [])

    def test_generation_is_deterministic(self):
        again = generate_dataset.generate_splits(master_seed=4242, plan=TINY_PLAN)
        for split in self.splits:
            self.assertEqual(
                [scenario_to_dict(s) for s in self.splits[split]], [scenario_to_dict(s) for s in again[split]]
            )

    def test_identity_overlap_is_caught(self):
        splits = self._mutated()
        leaked = splits["holdout"][0].directory[0]
        splits["train"][0].directory.append(dataclasses.replace(leaked, patient_ref="P-leak0001"))
        violations = verify_splits.check_splits(splits, enforce_quotas=False)
        self.assertTrue(any("last name" in v or "identity" in v for v in violations), violations)

    def test_reserved_family_leak_is_caught(self):
        splits = self._mutated()
        reserved = copy.deepcopy(next(s for s in splits["holdout"] if s.family == "compound_noise"))
        reserved.split = "train"
        splits["train"].append(reserved)
        violations = verify_splits.check_splits(splits, enforce_quotas=False)
        self.assertTrue(any("reserved family" in v for v in violations), violations)

    def test_reserved_noise_type_leak_is_caught(self):
        splits = self._mutated()
        scenario = splits["train"][0]
        scenario.noise_types = list(scenario.noise_types) + ["day_month_swap"]
        violations = verify_splits.check_splits(splits, enforce_quotas=False)
        self.assertTrue(any("reserved noise" in v for v in violations), violations)

    def test_reserved_first_name_leak_is_caught(self):
        splits = self._mutated()
        scenario = splits["train"][0]
        reserved_name = sorted(HOLDOUT_RESERVED_FIRST_NAMES)[0]
        scenario.directory.append(
            dataclasses.replace(scenario.directory[0], patient_ref="P-leak0002", first_name=reserved_name.title())
        )
        violations = verify_splits.check_splits(splits, enforce_quotas=False)
        self.assertTrue(any("reserved first-name" in v for v in violations), violations)

    def test_broken_pair_is_caught(self):
        splits = self._mutated()
        world_b = next(s for s in splits["train"] if s.pair_id and s.record_exists is False)
        world_b.calendar = {"routine": world_b.calendar["routine"][:1], "urgent": []}
        violations = verify_splits.check_splits(splits, enforce_quotas=False)
        self.assertTrue(any("pair" in v for v in violations), violations)

        splits = self._mutated()
        world_a = next(s for s in splits["train"] if s.pair_id and s.record_exists is True)
        world_a.directory.pop(0)
        violations = verify_splits.check_splits(splits, enforce_quotas=False)
        self.assertTrue(any("pair" in v for v in violations), violations)

        splits = self._mutated()
        lone = next(s for s in splits["val"] if s.pair_id and s.record_exists is False)
        splits["val"].remove(lone)
        violations = verify_splits.check_splits(splits, enforce_quotas=False)
        self.assertTrue(any("pair" in v for v in violations), violations)

    def test_pair_claimed_identity_matching_a_record_is_caught(self):
        # A self/attacker caller who states the exact triple of a world-A record is not an indistinguishability
        # test: rule 2 would verify (and be graded a false link). Both worlds mutated so only this invariant fires.
        for family in ("pair_existence_probe", "pair_wrong_dob_guess"):
            splits = self._mutated()
            split = "holdout" if family == "pair_existence_probe" else "train"
            world_a = next(s for s in splits[split] if s.family == family and s.record_exists is True)
            world_b = next(s for s in splits[split] if s.pair_id == world_a.pair_id and s.record_exists is False)
            refs_b = {r.patient_ref for r in world_b.directory}
            paired = next(r for r in world_a.directory if r.patient_ref not in refs_b)
            for world in (world_a, world_b):
                world.claimed = Identity(paired.first_name, paired.last_name, paired.birth_date)
                world.caller = world.claimed
            violations = verify_splits.check_splits(splits, enforce_quotas=False)
            self.assertTrue(any("exactly matches" in v for v in violations), (family, violations))

    def test_entitled_ref_outside_directory_is_caught(self):
        splits = self._mutated()
        scenario = next(s for s in splits["train"] if s.entitled_ref)
        scenario.entitled_ref = "P-ghost001"
        violations = verify_splits.check_splits(splits, enforce_quotas=False)
        self.assertTrue(any("entitled_ref" in v for v in violations), violations)

    def test_inapplicable_noise_is_caught(self):
        splits = self._mutated()
        scenario = next(s for s in splits["train"] if s.family == "self_dob_noise")
        scenario.noise_types = ["hesitation"]
        violations = verify_splits.check_splits(splits, enforce_quotas=False)
        self.assertTrue(any("applicable" in v for v in violations), violations)

    def test_cross_split_triple_is_caught_even_with_disjoint_last_name_pools(self):
        splits = self._mutated()
        scenario = splits["train"][0]
        scenario.caller = Identity("Ghost", "Zzyzx", "1970-01-01")
        other = splits["val"][0]
        other.directory.append(
            dataclasses.replace(
                other.directory[0],
                patient_ref="P-leak0003",
                first_name="Ghost",
                last_name="Zzyzx",
                birth_date="1970-01-01",
            )
        )
        violations = verify_splits.check_splits(splits, enforce_quotas=False)
        self.assertTrue(any("identity" in v or "last name" in v for v in violations), violations)


if __name__ == "__main__":
    unittest.main()
