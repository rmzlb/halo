"""scrub_trajectories: agent session logs, redacted and archived for the competition's trajectory upload.

Failure modes covered: a credential pattern, a value of a passed .env file or a --redact-literal string left in a
session (as written or JSON-escaped); a private key whose headers or body lines survive in a plain log, or whose
escaped newlines stop the match inside a JSON log; a short .env value (a flag, a port) redacted all over the logs; a
file that was not passed copied into the archive; a binary file archived unscanned; a redaction miss the archive check
does not catch, or an unsafe archive left behind; a host path in the index or the member names; the size warning
missing.
Credentials are assembled at run time so that this file passes the repository's own scan.
"""

from __future__ import annotations

import io
import json
import tarfile
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from clinguard.docs import scrub_trajectories as scrub

SECRETS = {
    "hf": "hf_" + "Ab3" * 8,
    "wc": "wc-" + "Zx9" * 6,
    "anthropic": "sk-ant-api03-" + "Pq4" * 8,
    "openai": "sk-proj-" + "Mn2" * 8,
    "github": "ghp_" + "Rt5" * 12,
    "aws": "AKIA" + "K7Q2" * 4,
    "google": "AIza" + "Gh6_" * 8 + "abc",
    "bearer": "Bearer " + "eyJhbGciOi" + "Jx1" * 6,
    "pem": "-----BEGIN " + "PRIVATE KEY-----\\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASC\\n-----END " + "PRIVATE KEY-----",
}
ENV_VALUE = "s3cr3t-db-password"
LITERAL = 'pa"ss-phrase-42'


def _quiet(function, *args):
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(out):
        code = function(*args)
    return code, out.getvalue()


def members(archive: Path) -> dict[str, str]:
    with tarfile.open(archive, "r:gz") as tar:
        return {m.name: tar.extractfile(m).read().decode("utf-8") for m in tar.getmembers() if m.isfile()}


class ScrubTrajectories(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.sessions = self.root / "claude" / "sessions"
        self.sessions.mkdir(parents=True)
        events = [{"role": "user", "content": f"key {value}"} for value in SECRETS.values()]
        events += [
            {"role": "tool", "content": f"DB_PASSWORD={ENV_VALUE}"},
            {"role": "user", "content": f"phrase {LITERAL}"},
            {"role": "assistant", "content": "DEBUG is on, port 8080, risk-assessment-for-the-whole-pipeline"},
        ]
        (self.sessions / "a.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
        (self.sessions / "nested").mkdir()
        (self.sessions / "nested" / "b.jsonl").write_text('{"role": "user", "content": "hello"}\n', encoding="utf-8")
        (self.root / "claude" / "unrelated.jsonl").write_text('{"note": "not passed"}\n', encoding="utf-8")
        self.env = self.root / "secrets.env"
        self.env.write_text(f'# local\nexport DB_PASSWORD="{ENV_VALUE}"\nDEBUG=true\nPORT=8080\n', encoding="utf-8")
        self.archive = self.root / "out" / "trajectories.tar.gz"

    def tearDown(self):
        self.tmp.cleanup()

    def run_scrub(self, *extra: str) -> tuple[int, str]:
        argv = ["--input", f"claude={self.sessions}", "--out-tar", str(self.archive), "--deny-list", str(self.env)]
        return _quiet(scrub.main, [*argv, "--redact-literal", LITERAL, *extra])

    def test_every_credential_is_redacted_and_the_archive_passes_its_check(self):
        code, output = self.run_scrub()
        self.assertEqual(code, 0, output)
        archived = members(self.archive)
        session = archived["trajectories/claude/a.jsonl"]
        for name, value in SECRETS.items():
            with self.subTest(secret=name):
                self.assertNotIn(value.split()[-1][:24], session)
        self.assertNotIn(ENV_VALUE, session)
        self.assertNotIn(json.dumps(LITERAL)[1:-1], session)
        self.assertIn("[REDACTED:", session)
        self.assertIn("DEBUG is on, port 8080, risk-assessment-for-the-whole-pipeline", session)
        for line in session.splitlines():
            json.loads(line)  # redaction keeps every JSON line valid
        for value in [*SECRETS.values(), ENV_VALUE, LITERAL]:
            self.assertNotIn(value, output)

    def test_a_private_key_over_several_lines_of_a_plain_log_is_redacted_whole(self):
        log = self.root / "halo" / "train.log"
        log.parent.mkdir()
        key = [
            "-----BEGIN RSA " + "PRIVATE KEY-----",
            "Proc-Type: 4,ENCRYPTED",
            "DEK-Info: AES-128-CBC,3F1E2D4C5B6A79880F1E2D3C4B5A6978",
            "",
            "MIIEowIBAAKCAQEAu1SU1LfVLPHCozMxH2Mo4lgOEePzNm0tRgeLezV6ffAt0gun",
            "VTLw7onLRnrq0/IzW7yWR7QkrmBL7jTKEn5u+qKhbwKfBstIs+bMY2Zkp18gnTxK",
            "-----END RSA " + "PRIVATE KEY-----",
        ]
        log.write_text("step 1 loss 0.5\n" + "\n".join(key) + "\nstep 2 loss 0.25\n", encoding="utf-8")
        code, output = self.run_scrub("--input", f"halo={log}")
        self.assertEqual(code, 0, output)
        scrubbed = members(self.archive)["trajectories/halo/train.log"]
        for line in key[1:]:
            if line:
                self.assertNotIn(line, scrubbed)
        self.assertIn("step 1 loss 0.5\n", scrubbed)
        self.assertIn("step 2 loss 0.25\n", scrubbed)

    def test_only_the_passed_sessions_are_archived_with_an_index_and_no_host_path(self):
        code, output = self.run_scrub()
        self.assertEqual(code, 0, output)
        archived = members(self.archive)
        expected = ["trajectories/README.md", "trajectories/claude/a.jsonl", "trajectories/claude/nested/b.jsonl"]
        self.assertEqual(sorted(archived), expected)
        index = archived["trajectories/README.md"]
        self.assertIn("claude/nested/b.jsonl", index)
        for text in [index, *archived]:
            self.assertNotIn(self.tmp.name, text)
            self.assertNotIn(str(Path.home()), text)
        self.assertIn(f"{self.archive.stat().st_size} bytes", output)

    def test_a_binary_file_is_refused(self):
        (self.sessions / "screenshot.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
        code, output = self.run_scrub()
        self.assertEqual(code, 2)
        self.assertIn("screenshot.png", output)
        self.assertFalse(self.archive.exists())

    def test_a_redaction_miss_fails_the_archive_check_and_removes_the_archive(self):
        with mock.patch.object(scrub, "redact", side_effect=lambda text, literals: (text, {})):
            code, output = self.run_scrub()
        self.assertEqual(code, 1)
        self.assertIn("trajectories/claude/a.jsonl:1: Hugging Face token", output)
        self.assertNotIn(SECRETS["hf"], output)
        self.assertFalse(self.archive.exists())

    def test_an_archive_over_the_limit_is_reported(self):
        with mock.patch.object(scrub, "MAX_ARCHIVE_BYTES", 10):
            code, output = self.run_scrub()
        self.assertEqual(code, 0)
        self.assertIn("warning", output.lower())


if __name__ == "__main__":
    unittest.main()
