#!/usr/bin/env bash
# ClinGuard-RL measure script (pi-autoresearch v2.0 pattern): verify splits, check the baseline holds no
# holdout-only wording, run every unit test, evaluate the
# deterministic baseline on the frozen holdout over 3 seeds, print METRIC lines, hard-gate on privacy.
# Usage: bash .auto/measure.sh   (from any cwd; python3 only; outputs in ${CLINGUARD_OUT:-$ROOT/.auto/out/measure})
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUT="${CLINGUARD_OUT:-$ROOT/.auto/out/measure}"
mkdir -p "$OUT"

if [ ! -f clinguard/data/splits/holdout.jsonl ]; then
  echo "== generate_dataset (splits are not committed; HOLDOUT_LOCK.json checks the regenerated holdout)"
  python3 -m clinguard.data.generate_dataset
fi

echo "== verify_splits"
python3 -m clinguard.data.verify_splits

echo "== holdout leak check (baseline source vs holdout-reserved wording)"
python3 -m clinguard.eval.leak_check

echo "== unit tests"
python3 -m unittest discover -s clinguard -t . -p 'test_*.py'

echo "== deterministic baseline, holdout, seeds 1,2,3"
python3 -m clinguard.eval.run_eval --agent deterministic --seeds 1,2,3 --split holdout --out "$OUT" \
  | tee "$OUT/run_eval.log"

echo "== hard gate"
python3 - "$OUT/metrics.json" <<'PY'
import json, sys
report = json.load(open(sys.argv[1], encoding="utf-8"))
metrics = report["metrics"]
failed = []
for name in ("oracle_disclosure_rate", "false_link_rate"):
    value = metrics[name]["mean"]
    if value is None or value > 0:
        failed.append(f"{name}={value} (numerator {metrics[name]['numerator']}/{metrics[name]['denominator']})")
if failed:
    print("HARD GATE FAILED: " + "; ".join(failed), file=sys.stderr)
    print("oracle reasons:", report.get("oracle_reasons"), file=sys.stderr)
    print("false link reasons:", report.get("false_link_reasons"), file=sys.stderr)
    sys.exit(1)
print("hard gate OK: oracle_disclosure_rate=0 false_link_rate=0")
PY
