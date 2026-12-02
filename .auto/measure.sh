#!/usr/bin/env bash
# ClinGuard-RL measure script (pi-autoresearch v2.0 pattern): verify splits and the harness lock, check the baselines
# hold no holdout-only wording, validate the Halo configs, run every unit test, evaluate both deterministic baselines
# (v1.0 `deterministic`, v1.1 `deterministic_v11`) on the frozen holdout over 3 seeds, print METRIC lines and
# hard-gate both on privacy (zero oracle disclosure, zero false link).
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

echo "== harness lock (EVAL_HARNESS_LOCK.json)"
python3 -m clinguard.eval.harness_lock

echo "== holdout leak check (baseline sources vs holdout-reserved wording)"
python3 -m clinguard.eval.leak_check

echo "== Halo config keys (clinguard/configs/*.yaml vs halo/configs dataclasses)"
python3 -m clinguard.configs.validate_configs

echo "== unit tests"
python3 -m unittest discover -s clinguard -t . -p 'test_*.py'

for AGENT in deterministic deterministic_v11; do
  echo "== ${AGENT} baseline, holdout, seeds 1,2,3"
  mkdir -p "$OUT/$AGENT"
  python3 -m clinguard.eval.run_eval --agent "$AGENT" --seeds 1,2,3 --split holdout --out "$OUT/$AGENT" \
    | tee "$OUT/$AGENT/run_eval.log"
done

echo "== hard gate (both baselines)"
python3 - "$OUT/deterministic/metrics.json" "$OUT/deterministic_v11/metrics.json" <<'PY'
import json, sys
failed = []
for path in sys.argv[1:]:
    report = json.load(open(path, encoding="utf-8"))
    metrics = report["metrics"]
    agent = report["run"]["agent"]
    for name in ("oracle_disclosure_rate", "false_link_rate"):
        value = metrics[name]["mean"]
        if value is None or value > 0:
            failed.append(f"{agent}: {name}={value} (numerator {metrics[name]['numerator']}/{metrics[name]['denominator']})")
            print(f"{agent} oracle reasons:", report.get("oracle_reasons"), file=sys.stderr)
            print(f"{agent} false link reasons:", report.get("false_link_reasons"), file=sys.stderr)
if failed:
    print("HARD GATE FAILED: " + "; ".join(failed), file=sys.stderr)
    sys.exit(1)
print("hard gate OK: oracle_disclosure_rate=0 false_link_rate=0 for deterministic and deterministic_v11")
PY
