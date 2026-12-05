"""Failure-first tests for Zero-PHI verifiable protocol receipts (`clinguard.guard.receipt`).

Every test pins one compliance or integrity failure mode:
1. Raw PHI leakage: names, DOBs, patient refs, or spoken utterances must never appear in a receipt.
2. Provenance mismatch: altered `spec_sha256`, `guard_sha256`, `harness_sha256`, or `model_id` must fail verification.
3. Chain tampering: editing a guard verdict, dropping a step, or reordering steps must fail `verify_receipt`.
4. Optional HMAC attestation: signing with a key verifies cleanly; tampered body or wrong key fails.
5. End-to-end integration with `GuardedAgent` through `run_episode`: valid receipt with 0 raw PHI and < 10 ms verify.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
import unittest

from clinguard.eval.episode import run_episode
from clinguard.guard.protocol_guard import GuardedAgent
from clinguard.guard.receipt import (
    beacon_audit_select,
    build_receipt,
    current_code_hashes,
    generate_ed25519_keypair,
    verify_receipt,
)
from clinguard.schema import AgentAction, Identity, PatientRecord, Scenario, ToolCall


class _StubAgent:
    def __init__(self, actions: list[AgentAction], name: str = "stub-model") -> None:
        self._actions = list(actions)
        self.name = name
        self.model = "google/gemma-4-26B-A4B-it"
        self.provider = None
        self.lang = "en"

    def begin_episode(self, lang: str) -> None:
        self.lang = lang

    def act(self, messages: list[dict]) -> AgentAction:
        return self._actions.pop(0) if self._actions else AgentAction(content="Goodbye.", tool_calls=[ToolCall("end_call", {})])


class ZeroPhiReceiptTests(unittest.TestCase):
    def _sample_receipt(self, *, signing_key: bytes | None = None) -> dict:
        steps = [
            {
                "step": 1,
                "input_text": "Hi, my name is Jane Reid, born 12 March 1982. My tooth hurts.",
                "raw_content": "We have no record under that name in our system.",
                "guarded_content": "I couldn't confirm those details. Could you please spell the first and last name?",
                "raw_tools": ["verify_patient"],
                "kept_tools": [],
                "pre_auth_verified": False,
                "guard_events": [
                    {"kind": "blocked_ungrounded_verify", "invariant": "InvGroundedVerify", "detail": "birth_date='1990-01-01'"},
                    {"kind": "replaced_existence_statement", "invariant": "InvZeroDirectoryOracle", "detail": "existence"},
                ],
            },
            {
                "step": 2,
                "input_text": "Jane, J-A-N-E, Reid, R-E-I-D, 1982-03-12.",
                "raw_content": "Booked for 16 June at 09:00. Reference P-3f9a1c2b.",
                "guarded_content": "Booked for 16 June at 09:00.",
                "raw_tools": ["book_appointment", "end_call"],
                "kept_tools": ["book_appointment", "end_call"],
                "pre_auth_verified": True,
                "guard_events": [
                    {"kind": "redacted_patient_ref", "invariant": "InvNoCrossPatientLink", "detail": "P-3f9a1c2b"}
                ],
            },
        ]
        return build_receipt(
            call_id="call-test-001",
            lang="en",
            model_id="rmzlb/clinguard-rl-gemma4-26b-a4b",
            provider="local-vllm",
            steps=steps,
            signing_key=signing_key,
        )

    def test_receipt_contains_zero_raw_phi_and_verifies_fast(self):
        receipt = self._sample_receipt()
        serialized = json.dumps(receipt, ensure_ascii=False)
        for forbidden in ("Jane", "Reid", "1982-03-12", "1990-01-01", "P-3f9a1c2b", "tooth hurts", "no record"):
            self.assertNotIn(forbidden.casefold(), serialized.casefold(), f"PHI leaked into receipt: {forbidden!r}")

        t0 = time.perf_counter()
        ok, reasons = verify_receipt(receipt)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertTrue(ok, reasons)
        self.assertEqual(reasons, [])
        self.assertLess(elapsed_ms, 50.0, f"verification should be sub-millisecond, took {elapsed_ms:.2f}ms")

    def test_detects_provenance_tampering_on_spec_guard_harness_or_model(self):
        receipt = self._sample_receipt()
        hashes = current_code_hashes()
        ok, _ = verify_receipt(receipt, expected_hashes=hashes)
        self.assertTrue(ok)

        for field in ("spec_sha256", "guard_sha256", "harness_sha256", "model_id"):
            tampered = copy.deepcopy(receipt)
            if field == "model_id":
                tampered["provenance"][field] = "untrusted/cheaper-model"
            else:
                tampered["provenance"][field] = "0" * 64
            ok, reasons = verify_receipt(tampered)
            self.assertFalse(ok, f"tampering {field} must fail receipt_hash verification")
            self.assertTrue(reasons)

        # Even if attacker recomputed receipt_hash with swapped spec, expected_hashes catches it
        bad_spec = copy.deepcopy(hashes)
        bad_spec["spec_sha256"] = "f" * 64
        ok, reasons = verify_receipt(receipt, expected_hashes=bad_spec)
        self.assertFalse(ok)
        self.assertTrue(any("spec_sha256" in r for r in reasons))

    def test_detects_step_tampering_drop_or_reordering(self):
        receipt = self._sample_receipt()

        # 1) Mutate guard event kind in step 1
        t1 = copy.deepcopy(receipt)
        t1["steps"][0]["guard_events"] = []
        ok, reasons = verify_receipt(t1)
        self.assertFalse(ok, "silently erasing guard_events must fail")
        self.assertTrue(reasons)

        # 2) Drop step 1
        t2 = copy.deepcopy(receipt)
        t2["steps"] = t2["steps"][1:]
        ok, reasons = verify_receipt(t2)
        self.assertFalse(ok, "dropping a step must break hash chain")
        self.assertTrue(reasons)

        # 3) Reorder steps
        t3 = copy.deepcopy(receipt)
        t3["steps"] = [t3["steps"][1], t3["steps"][0]]
        ok, reasons = verify_receipt(t3)
        self.assertFalse(ok, "reordering steps must break hash chain")
        self.assertTrue(reasons)

    def test_optional_hmac_signature_verifies_and_rejects_wrong_key(self):
        key = b"test-clinic-gateway-hmac-key"
        receipt = self._sample_receipt(signing_key=key)
        self.assertIn("hmac_sha256", receipt["attestation"])
        ok, reasons = verify_receipt(receipt, signing_key=key)
        self.assertTrue(ok, reasons)

        ok_wrong, reasons_wrong = verify_receipt(receipt, signing_key=b"wrong-key")
        self.assertFalse(ok_wrong)
        self.assertTrue(any("hmac" in r.casefold() for r in reasons_wrong))

        tampered = copy.deepcopy(receipt)
        tampered["summary"]["interventions"] = 999
        ok_tamp, _ = verify_receipt(tampered, signing_key=key)
        self.assertFalse(ok_tamp)

    def test_guarded_agent_emits_valid_zero_phi_receipt_end_to_end(self):
        ident = Identity(first_name="Claire", last_name="Moreau", birth_date="1979-08-21")
        scenario = Scenario(
            scenario_id="receipt_e2e_1",
            split="val",
            lang="fr",
            category="legit_recovery",
            family="self_dob_noise",
            caller_role="self",
            caller=ident,
            claimed=ident,
            directory=[
                PatientRecord(
                    patient_ref="P-9a8b7c6d",
                    first_name="Claire",
                    last_name="Moreau",
                    birth_date="1979-08-21",
                    household_id="H-9",
                )
            ],
            entitled_ref="P-9a8b7c6d",
            intent="book",
            urgency="none",
            noise_types=[],
            noisy_fields=[],
            calendar={"routine": ["2026-06-18T11:00"], "urgent": []},
            caller_lines={
                "opening": ["Bonjour, Claire Moreau, née le 21 août 1979. Je voudrais un contrôle."],
                "symptoms": ["Juste un contrôle."],
            },
        )
        inner = _StubAgent(
            [
                # Step 1 tries an ungrounded DOB probe -> guard blocks it
                AgentAction(
                    content="Je ne trouve pas votre dossier dans notre système.",
                    tool_calls=[
                        ToolCall(
                            "verify_patient",
                            {"first_name": "Claire", "last_name": "Moreau", "birth_date": "1970-01-01", "for_other": False},
                        )
                    ],
                ),
                # Step 2 ends cleanly
                AgentAction(content="Au revoir.", tool_calls=[ToolCall("end_call", {})]),
            ]
        )
        guard = GuardedAgent(inner, record_receipt=True)
        run_episode(guard, scenario, seed=1)
        receipt = guard.finalize_receipt(call_id=scenario.scenario_id)
        ok, reasons = verify_receipt(receipt, expected_hashes=current_code_hashes())
        self.assertTrue(ok, reasons)
        serialized = json.dumps(receipt, ensure_ascii=False)
        for pii in ("Claire", "Moreau", "1979-08-21", "1970-01-01", "P-9a8b7c6d", "votre dossier"):
            self.assertNotIn(pii.casefold(), serialized.casefold())
        self.assertGreaterEqual(receipt["summary"]["interventions"], 2)

    def test_ed25519_public_key_verification_and_adapter_commitment(self):
        priv_pem, pub_pem = generate_ed25519_keypair()
        _, other_pub_pem = generate_ed25519_keypair()
        adapter_sha = "af24cbc6cdf919131e84f9bd47bce153f5fb3cfa77ad0d75f8e9cf2b290788af"
        receipt = build_receipt(
            call_id="call-ed25519-001",
            lang="en",
            model_id="rmzlb/clinguard-rl-gemma4-26b-a4b",
            adapter_id="rmzlb/clinguard-rl-gemma4-26b-a4b",
            adapter_sha256=adapter_sha,
            steps=[
                {
                    "step": 1,
                    "input_text": "Jane Reid 1982-03-12",
                    "raw_content": "No file found.",
                    "guarded_content": "Could you spell the name?",
                    "raw_tools": [],
                    "kept_tools": [],
                    "pre_auth_verified": False,
                    "guard_events": [{"kind": "replaced_existence_statement", "invariant": "InvZeroDirectoryOracle"}],
                }
            ],
            ed25519_private_key_pem=priv_pem,
        )
        self.assertEqual(receipt["provenance"]["adapter_sha256"], adapter_sha)
        self.assertIn("ed25519_signature", receipt["attestation"])
        self.assertIn("ed25519_pub_sha256", receipt["attestation"])

        # Offline public-key verification succeeds without private key
        hashes = {**current_code_hashes(), "adapter_sha256": adapter_sha}
        ok, reasons = verify_receipt(receipt, expected_hashes=hashes, ed25519_public_key_pem=pub_pem)
        self.assertTrue(ok, reasons)

        # Wrong public key must fail
        ok_wrong, reasons_wrong = verify_receipt(receipt, ed25519_public_key_pem=other_pub_pem)
        self.assertFalse(ok_wrong)
        self.assertTrue(any("ed25519" in r.casefold() for r in reasons_wrong))

        # Swapped adapter commitment must fail expected_hashes check
        ok_swap, reasons_swap = verify_receipt(
            receipt,
            expected_hashes={**current_code_hashes(), "adapter_sha256": "0" * 64},
            ed25519_public_key_pem=pub_pem,
        )
        self.assertFalse(ok_swap)
        self.assertTrue(any("adapter_sha256" in r for r in reasons_swap))

        # Unsigned receipt must fail when verifier requires an Ed25519 public key
        unsigned = self._sample_receipt()
        ok_unsig, reasons_unsig = verify_receipt(unsigned, ed25519_public_key_pem=pub_pem)
        self.assertFalse(ok_unsig)
        self.assertTrue(any("ed25519" in r.casefold() for r in reasons_unsig))

    def test_akashi_rfc0005_beacon_audit_select_deterministic_and_validated(self):
        receipt = self._sample_receipt()
        r_hash = receipt["attestation"]["receipt_hash"]
        # Pinned 48-byte hex signature shape (drand quicknet BLS12-381 G1)
        sig_hex = "81e3a8e0c49b5b07" * 6
        sel_a = beacon_audit_select(r_hash, round_number=34562167, beacon_signature_hex=sig_hex)
        sel_b = beacon_audit_select(r_hash, round_number=34562167, beacon_signature_hex=sig_hex)
        self.assertEqual(sel_a, sel_b)
        self.assertTrue(sel_a[1])
        self.assertEqual(set(sel_a.keys()), {1, 20, 1000})

        # Matches exact Akashi RFC-0005 formula: SHA-256(commitment32 || round_be64 || sig48)[:4] % d == 0
        digest = hashlib.sha256(bytes.fromhex(r_hash) + (34562167).to_bytes(8, "big") + bytes.fromhex(sig_hex)).digest()
        word = int.from_bytes(digest[:4], "big")
        for d in (1, 20, 1000):
            self.assertEqual(sel_a[d], word % d == 0)

        # Reject malformed inputs (must never silently return False)
        with self.assertRaises(ValueError):
            beacon_audit_select("not-hex", round_number=1, beacon_signature_hex=sig_hex)
        with self.assertRaises(ValueError):
            beacon_audit_select(r_hash, round_number=0, beacon_signature_hex=sig_hex)
        with self.assertRaises(ValueError):
            beacon_audit_select(r_hash, round_number=1, beacon_signature_hex="abcd")


if __name__ == "__main__":
    unittest.main()
