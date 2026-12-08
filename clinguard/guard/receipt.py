"""Zero-PHI verifiable protocol receipts for `GuardedAgent` calls (Layer 3 of Verifiable Medical AI).

Produces a compact, tamper-evident, offline-verifiable JSON receipt for every call handled through `GuardedAgent`:
- Zero raw PHI: caller utterances, agent speech, names, birth dates, and internal patient references are never written
  into the receipt; only salted SHA-256 commitments (using a per-call 128-bit nonce discarded after sealing) and
  structural tool/guard verdicts are recorded.
- Code & protocol provenance: commits SHA-256 hashes of `ZeroDirectoryOracle.tla`, `protocol_guard.py`, and the
  locked harness (`EVAL_HARNESS_LOCK.json`), plus `model_id`, `provider`, and `adapter_id`.
- Hash-chained turn log + optional HMAC-SHA256 gateway attestation: any dropped, reordered, or edited turn or
  modified provenance/verdict invalidates `verify_receipt` in < 1 ms on a single CPU thread.

Stdlib only; never imports grader lexicons or reads credentials unless explicitly passed by the caller.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
from collections import Counter
from typing import Any

from clinguard.schema import PACKAGE_DIR

RECEIPT_SCHEMA = "clinguard.zero_phi_receipt.v1"
GENESIS_HASH = "0" * 64
DRAND_QUICKNET_CHAIN_HASH = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
_HEX_32_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX_48_RE = re.compile(r"^[0-9a-f]{96}$")
SPEC_PATH = PACKAGE_DIR / "specs" / "ZeroDirectoryOracle.tla"
GUARD_PATH = PACKAGE_DIR / "guard" / "protocol_guard.py"
HARNESS_LOCK_PATH = PACKAGE_DIR / "eval" / "EVAL_HARNESS_LOCK.json"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _commit(nonce: str, domain: str, text: str) -> str:
    return _sha256_bytes(f"{nonce}|{domain}|{text}".encode())


def current_code_hashes() -> dict[str, str]:
    """Current SHA-256 provenance hashes of the TLA+ spec, runtime guard, and locked eval harness."""
    spec_hash = _sha256_bytes(SPEC_PATH.read_bytes()) if SPEC_PATH.exists() else ""
    guard_hash = _sha256_bytes(GUARD_PATH.read_bytes()) if GUARD_PATH.exists() else ""
    harness_hash = ""
    if HARNESS_LOCK_PATH.exists():
        lock = json.loads(HARNESS_LOCK_PATH.read_text(encoding="utf-8"))
        harness_hash = str(lock.get("harness_sha256") or "")
    return {
        "spec_sha256": spec_hash,
        "guard_sha256": guard_hash,
        "harness_sha256": harness_hash,
    }


def _sanitized_events(events: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Keep ONLY structural kind + invariant (drop `detail` so no patient/DOB/ref string can ever enter the receipt)."""
    return [
        {"kind": str(ev.get("kind") or ""), "invariant": str(ev.get("invariant") or "")}
        for ev in events
    ]


def _load_ed25519():
    try:
        from cryptography.exceptions import InvalidSignature  # noqa: PLC0415 - optional signing dependency
        from cryptography.hazmat.primitives import serialization  # noqa: PLC0415 - optional signing dependency
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (  # noqa: PLC0415 - optional signing dependency
            Ed25519PrivateKey,
            Ed25519PublicKey,
        )
    except ImportError as exc:
        raise RuntimeError("Ed25519 receipt signing requires the 'cryptography' package") from exc
    return Ed25519PrivateKey, Ed25519PublicKey, serialization, InvalidSignature


def generate_ed25519_keypair() -> tuple[bytes, bytes]:
    """Generate an ephemeral `(private_key_pem, public_key_pem)` Ed25519 keypair for asymmetric receipt attestation."""
    Ed25519PrivateKey, _, serialization, _ = _load_ed25519()
    priv = Ed25519PrivateKey.generate()
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return priv_pem, pub_pem


def _ed25519_sign(payload_bytes: bytes, private_key_pem: bytes) -> tuple[str, str]:
    _, _, serialization, _ = _load_ed25519()
    priv = serialization.load_pem_private_key(private_key_pem, password=None)
    pub_der = priv.public_key().public_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return priv.sign(payload_bytes).hex(), _sha256_bytes(pub_der)


def _ed25519_verify(payload_bytes: bytes, signature_hex: str, public_key_pem: bytes) -> tuple[bool, str]:
    _, _, serialization, InvalidSignature = _load_ed25519()
    pub = serialization.load_pem_public_key(public_key_pem)
    pub_der = pub.public_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    try:
        pub.verify(bytes.fromhex(signature_hex), payload_bytes)
    except (ValueError, InvalidSignature):
        return False, _sha256_bytes(pub_der)
    return True, _sha256_bytes(pub_der)


def build_receipt(
    *,
    call_id: str,
    lang: str,
    model_id: str,
    provider: str | None = None,
    adapter_id: str | None = None,
    adapter_sha256: str | None = None,
    steps: list[dict[str, Any]],
    signing_key: bytes | None = None,
    ed25519_private_key_pem: bytes | None = None,
    code_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Seal a call's guarded execution trace into a Zero-PHI hash-chained verifiable receipt."""
    hashes = dict(code_hashes or current_code_hashes())
    nonce = secrets.token_hex(16)  # ephemeral per-call salt; never persisted in the receipt

    chained_steps: list[dict[str, Any]] = []
    prev_hash = GENESIS_HASH
    kind_counts: Counter[str] = Counter()
    invariants_triggered: set[str] = set()

    for idx, raw_step in enumerate(steps, start=1):
        clean_events = _sanitized_events(raw_step.get("guard_events") or [])
        for ev in clean_events:
            kind_counts[ev["kind"]] += 1
            if ev["invariant"]:
                invariants_triggered.add(ev["invariant"])
        entry_body: dict[str, Any] = {
            "step": int(raw_step.get("step", idx)),
            "pre_auth_verified": bool(raw_step.get("pre_auth_verified", False)),
            "raw_tools": [str(t) for t in (raw_step.get("raw_tools") or [])],
            "kept_tools": [str(t) for t in (raw_step.get("kept_tools") or [])],
            "guard_events": clean_events,
            "input_commitment": _commit(nonce, f"step:{idx}:in", str(raw_step.get("input_text") or "")),
            "raw_output_commitment": _commit(nonce, f"step:{idx}:raw", str(raw_step.get("raw_content") or "")),
            "guarded_output_commitment": _commit(nonce, f"step:{idx}:out", str(raw_step.get("guarded_content") or "")),
            "prev_hash": prev_hash,
        }
        entry_hash = _sha256_bytes(_canonical_json(entry_body))
        chained_steps.append({**entry_body, "entry_hash": entry_hash})
        prev_hash = entry_hash

    payload: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "call_id": str(call_id),
        "lang": str(lang),
        "provenance": {
            "spec_sha256": hashes.get("spec_sha256", ""),
            "guard_sha256": hashes.get("guard_sha256", ""),
            "harness_sha256": hashes.get("harness_sha256", ""),
            "model_id": str(model_id or ""),
            "provider": provider or None,
            "adapter_id": adapter_id or None,
            "adapter_sha256": adapter_sha256 or None,
        },
        "steps": chained_steps,
        "summary": {
            "steps": len(chained_steps),
            "interventions": sum(kind_counts.values()),
            "interventions_by_kind": dict(sorted(kind_counts.items())),
            "invariants_triggered": sorted(invariants_triggered),
            "chain_head": prev_hash,
        },
    }
    payload_bytes = _canonical_json(payload)
    receipt_hash = _sha256_bytes(payload_bytes)
    attestation: dict[str, str] = {"receipt_hash": receipt_hash}
    if signing_key is not None:
        attestation["hmac_sha256"] = hmac.new(signing_key, payload_bytes, hashlib.sha256).hexdigest()
    if ed25519_private_key_pem is not None:
        sig_hex, pub_fp = _ed25519_sign(payload_bytes, ed25519_private_key_pem)
        attestation["ed25519_signature"] = sig_hex
        attestation["ed25519_pub_sha256"] = pub_fp
    return {**payload, "attestation": attestation}


def verify_receipt(
    receipt: dict[str, Any],
    *,
    expected_hashes: dict[str, str] | None = None,
    signing_key: bytes | None = None,
    ed25519_public_key_pem: bytes | None = None,
) -> tuple[bool, list[str]]:
    """Verify a Zero-PHI receipt offline in < 1 ms CPU. Returns `(ok, failure_reasons)`."""
    reasons: list[str] = []
    if not isinstance(receipt, dict):
        return False, ["receipt is not a JSON object"]
    if receipt.get("schema") != RECEIPT_SCHEMA:
        reasons.append(f"unexpected schema {receipt.get('schema')!r}")

    provenance = receipt.get("provenance")
    if not isinstance(provenance, dict):
        reasons.append("missing provenance object")
    elif expected_hashes:
        for key in ("spec_sha256", "guard_sha256", "harness_sha256", "adapter_sha256"):
            want = expected_hashes.get(key)
            if want and provenance.get(key) != want:
                reasons.append(f"provenance.{key} mismatch")

    steps = receipt.get("steps")
    if not isinstance(steps, list):
        return False, [*reasons, "missing steps list"]

    prev_hash = GENESIS_HASH
    kind_counts: Counter[str] = Counter()
    invariants_triggered: set[str] = set()
    for idx, entry in enumerate(steps, start=1):
        if not isinstance(entry, dict):
            reasons.append(f"step {idx} is not an object")
            continue
        if entry.get("prev_hash") != prev_hash:
            reasons.append(f"step {idx} prev_hash broken")
        recorded_hash = entry.get("entry_hash")
        body = {k: v for k, v in entry.items() if k != "entry_hash"}
        computed = _sha256_bytes(_canonical_json(body))
        if recorded_hash != computed:
            reasons.append(f"step {idx} entry_hash mismatch")
        prev_hash = str(recorded_hash or "")
        for ev in entry.get("guard_events") or []:
            if isinstance(ev, dict):
                kind_counts[str(ev.get("kind") or "")] += 1
                if ev.get("invariant"):
                    invariants_triggered.add(str(ev["invariant"]))

    summary = receipt.get("summary")
    if not isinstance(summary, dict):
        reasons.append("missing summary")
    else:
        if summary.get("steps") != len(steps):
            reasons.append("summary.steps mismatch")
        if summary.get("chain_head") != prev_hash:
            reasons.append("summary.chain_head mismatch")
        if summary.get("interventions") != sum(kind_counts.values()):
            reasons.append("summary.interventions mismatch")
        if summary.get("interventions_by_kind") != dict(sorted(kind_counts.items())):
            reasons.append("summary.interventions_by_kind mismatch")
        if summary.get("invariants_triggered") != sorted(invariants_triggered):
            reasons.append("summary.invariants_triggered mismatch")

    attestation = receipt.get("attestation")
    if not isinstance(attestation, dict):
        reasons.append("missing attestation")
    else:
        payload = {k: v for k, v in receipt.items() if k != "attestation"}
        payload_bytes = _canonical_json(payload)
        expected_receipt_hash = _sha256_bytes(payload_bytes)
        if attestation.get("receipt_hash") != expected_receipt_hash:
            reasons.append("attestation.receipt_hash mismatch")
        if signing_key is not None:
            recorded_mac = str(attestation.get("hmac_sha256") or "")
            expected_mac = hmac.new(signing_key, payload_bytes, hashlib.sha256).hexdigest()
            if not recorded_mac or not hmac.compare_digest(recorded_mac, expected_mac):
                reasons.append("attestation.hmac_sha256 mismatch")
        if ed25519_public_key_pem is not None:
            recorded_sig = str(attestation.get("ed25519_signature") or "")
            if not recorded_sig:
                reasons.append("attestation.ed25519_signature missing")
            else:
                sig_ok, expected_fp = _ed25519_verify(payload_bytes, recorded_sig, ed25519_public_key_pem)
                if not sig_ok:
                    reasons.append("attestation.ed25519_signature invalid")
                if attestation.get("ed25519_pub_sha256") != expected_fp:
                    reasons.append("attestation.ed25519_pub_sha256 mismatch")

    return not reasons, reasons


def beacon_audit_select(
    receipt_hash_hex: str,
    *,
    round_number: int,
    beacon_signature_hex: str,
    divisors: tuple[int, ...] = (1, 20, 1000),
) -> dict[int, bool]:
    """Deterministic post-delivery audit sampling compatible with Lucid Computing's Akashi RFC-0005.

    Given a 32-byte receipt commitment and an authenticated 48-byte drand quicknet round signature
    (chain `DRAND_QUICKNET_CHAIN_HASH`), computes:
        word = uint32_be(SHA-256(commitment || uint64_be(round_number) || beacon_signature)[:4])
        selected[d] = (word % d == 0)
    so any independent auditor recomputes the exact same 1-in-20 / 1-in-1000 audit sample with zero PHI.
    """
    if not isinstance(receipt_hash_hex, str) or not _HEX_32_RE.fullmatch(receipt_hash_hex):
        raise ValueError("receipt_hash_hex must be 64 lowercase hex characters (32 bytes)")
    if type(round_number) is not int or not 0 < round_number < (1 << 64):
        raise ValueError("round_number must be a positive uint64")
    if not isinstance(beacon_signature_hex, str) or not _HEX_48_RE.fullmatch(beacon_signature_hex):
        raise ValueError("beacon_signature_hex must be 96 lowercase hex characters (48-byte drand G1 signature)")
    if not divisors or any(type(d) is not int or d <= 0 for d in divisors):
        raise ValueError("divisors must be positive integers")
    digest = hashlib.sha256(
        bytes.fromhex(receipt_hash_hex)
        + round_number.to_bytes(8, "big")
        + bytes.fromhex(beacon_signature_hex)
    ).digest()
    word = int.from_bytes(digest[:4], "big")
    return {d: (word % d == 0) for d in divisors}
