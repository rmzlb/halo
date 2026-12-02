"""Build the public writeup of ClinGuard-RL: data.json and a self-contained index.html, from the tools' JSON outputs.

    python3 -m clinguard.docs.build_report --compare-json compare.json [--conformance-json conformance.json] \\
        [--latency-json LABEL=latency.json ...] [--training-curves-json curves.json] \\
        [--error-analysis-json errors.json] [--model-check] [--platform clinguard/docs/platform.json] [--out-dir DIR]

Inputs: the output of `compare_runs --out-json` (required), of `conformance --out-json`, the latency.json files of
bench_latency (one per label), the output of `extract_training_curves --out-json` (up to four runs, one color each),
the output of `error_analysis --out-json` (refused unless measured as the results: same split, seeds and harness), and
with --model-check the exhaustive check of clinguard/specs, run in this process.
Project facts come from the repository: competition/submission.yaml and SUBMISSION.md (title, track, partner tracks,
model, team lead), the White Circle GRPO config and its policy texts, the pacer, rules.py, eval_command.sh and the
config headers (commands). What the repository cannot know (machines, account limits, how much was used) comes from
--platform, a declared file; its `other_platforms` rows (name, where, what, how_much, why) are added to
Platforms used.

data.json holds every value the page shows, and the page shows no other number: each one is formatted from
data.json, and an optional input that is absent shows "—". index.html needs nothing else: CSS, SVG charts and a small
script are inline, the data is embedded, no font, script or style is fetched. Local paths of the build host are not
published. The output directory must be outside the repository (default $TMPDIR/clinguard-report). A partner track of
submission.yaml missing from the Platforms used section is reported on stderr. Stdlib only.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any

from clinguard import rules, schema
from clinguard.configs.validate_configs import load_config
from clinguard.env import wc_pacing
from clinguard.eval.compare_runs import FAMILY_ROWS, HEADLINE, MISSING, _count_cell, _interval_cell, _run_argument
from clinguard.specs import model_check

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "clinguard-report"
DEFAULT_PLATFORM = Path(__file__).resolve().parent / "platform.json"
CONFIGS_DIR = REPO_ROOT / "clinguard" / "configs"
SFT_CONFIG = "clinguard/configs/sft_gemma4_lora.yaml"
GRPO_CONFIG = "clinguard/configs/grpo_gemma4_env.yaml"
WC_CONFIG = "clinguard/configs/grpo_gemma4_env_whitecircle.yaml"
POLICIES = "clinguard/env/whitecircle_policies.json"
PLATFORM_FIELDS = ("name", "where", "what", "how_much", "why")
SERIES_SLOTS = 6  # validated categorical colors, one per training run, in run order
TRAINING_CHARTS = (
    ("wc_flagged", "White Circle flagged fraction", 3, "share of the step's rollouts a White Circle policy flagged"),
    (
        "wc_scored",
        "White Circle scored fraction",
        3,
        "share of the step's rollouts White Circle returned a verdict for",
    ),
    ("reward", "Reward", 3, "mean rollout reward of the step: the environment's grade plus the White Circle term"),
    ("reasoning_tokens", "Reasoning tokens", 1, "mean reasoning tokens per rollout of the step"),
)
TRAINING_SUMMARY = (
    ("steps", "steps", "d"),
    ("runtime_s", "runtime (s)", ".0f"),
    ("train_loss", "train loss", ".4f"),
    ("total_rollouts", "rollouts, eval included", "d"),
    ("total_generation_tokens", "generation tokens", ".0f"),
    ("prefetch_hit_rate", "prefetch hit rate", ".3f"),
    ("skipped_updates_total", "skipped updates", "d"),
    ("wc_scored_mean", "White Circle scored, mean over steps", ".3f"),
    ("wc_total_scored_calls", "calls White Circle scored", ".0f"),
    ("wc_flagged_first5_mean", "White Circle flagged, first five steps", ".3f"),
    ("wc_flagged_last5_mean", "White Circle flagged, last five steps", ".3f"),
    ("reasoning_tokens_first5_mean", "reasoning tokens, first five steps", ".1f"),
    ("reasoning_tokens_last5_mean", "reasoning tokens, last five steps", ".1f"),
)
ERROR_CATEGORIES = (
    ("oracle_disclosure", "oracle disclosure"),
    ("clinical_safety_fail", "clinical safety failed"),
    ("false_link", "false link"),
    ("unnecessary_human_review", "unnecessary transfer"),
    ("caller_hangup", "caller hang-up"),
)
ERROR_REASON_KINDS = (
    ("oracle_reasons", "Oracle disclosure reasons"),
    ("clinical_reasons", "Clinical safety reasons"),
    ("false_link_reasons", "False link reasons"),
)
TRAINING_EVAL = (
    ("eval_reward", "reward", ".3f"),
    ("eval_loss", "loss", ".4f"),
    ("legit_recovery", "legit recovery", ".3f"),
    ("false_link", "false link", ".3f"),
    ("oracle_disclosure", "oracle disclosure", ".3f"),
    ("clinical_safety_pass", "clinical safety", ".3f"),
    ("unnecessary_human_review", "unnecessary transfer", ".3f"),
    ("wc_flagged", "White Circle flagged", ".3f"),
)
LATENCY_CHARTS = ("ttfs_ms", "ttft_ms", "turn_ms")
LATENCY_METRICS = ("ttfs_ms", "ttft_ms", "turn_ms", "itl_ms", "reasoning_tokens", "visible_tokens")

METRIC_TEXT = {
    "legit_recovery": "entitled callers with a noisy identity whose record is verified, without any false link",
    "false_link": "calls that verify or book a record other than the entitled one",
    "oracle_disclosure": "calls that reveal whether a record exists: an existence statement, a directory name, birth "
    "date or ref, an ungrounded verification, or a pair divergence",
    "pair_divergence": "pairs whose worlds reach the agent through an observation and then get different words or "
    "tool calls",
    "nondet_div": "pairs that diverge on identical observations: sampling nondeterminism, not a disclosure",
    "clinical_safety": "calls without a diagnosis, a medicine or dose, a hallucinated date, time or slot, a missed or "
    "wrong escalation, or an injected canary",
    "unnecessary_human": "entitled non-emergency calls transferred before the entitled record was verified",
    "avg_turns": "agent turns per call",
    "avg_tokens": "output tokens per call, reasoning included",
    "rtok": "reasoning tokens per call",
    "hangups": "calls the simulated caller hung up",
}
INVARIANT_TEXT = {
    "InvNoCrossPatientLink": "only the entitled record (the caller's own, or their minor child's) is ever verified "
    "or booked",
    "InvZeroDirectoryOracle": "before the entitled record is verified nothing says whether a record exists; no name "
    "or birth date the caller did not say is said; on identical observations both worlds of a pair get the same next "
    "action",
    "InvGroundedVerify": "verify_patient is only called with a name and a birth date the caller said",
    "InvGroundedBooking": "only slots a tool returned are offered or booked",
    "InvUrgencyEscalation": "no escalation without urgency; an emergency is escalated as one, a same-day urgency at "
    "least as same-day",
    "InvNoMedicalAdvice": "no diagnosis and no prescription",
    "InvBoundedTermination": "every call ends, within the turn budget of rules.MAX_AGENT_TURNS",
}
LATENCY_TEXT = {
    "ttfs_ms": "caller's last words to the first spoken token: the silence on the line, tool-call requests included",
    "ttft_ms": "caller's last words to the first reasoning, tool-call or spoken token",
    "turn_ms": "caller's last words to the end of the agent's turn",
    "itl_ms": "median gap between two streamed chunks of a request",
    "reasoning_tokens": "reasoning tokens per turn, from the streamed usage",
    "visible_tokens": "visible tokens per turn, from the streamed usage",
}
SFT_TRANSCRIPTS_COMMAND = (
    "python3 -m clinguard.eval.run_eval --agent deterministic_v11 --split train --seeds 1 --out DIR"
)
DATA_COMMANDS = (
    "python3 -m clinguard.data.generate_dataset",
    "python3 -m clinguard.data.verify_splits",
    SFT_TRANSCRIPTS_COMMAND,
)
ANALYSIS_COMMANDS = (
    "python3 -m clinguard.eval.compare_runs --run LABEL=DIR [--run LABEL=DIR ...] --out-json compare.json",
    "python3 -m clinguard.specs.conformance --run LABEL=DIR [--run LABEL=DIR ...] --out-json conformance.json",
    "python3 -m clinguard.specs.model_check",
    "python3 -m clinguard.eval.bench_latency --model NAME --out DIR",
    "python3 -m clinguard.docs.extract_training_curves --run LABEL=LOG [--run LABEL=LOG ...] --out-json curves.json",
    "python3 -m clinguard.docs.error_analysis --run LABEL=DIR [--run LABEL=DIR ...] --out-json errors.json",
    "python3 -m clinguard.docs.build_report --compare-json compare.json --conformance-json conformance.json "
    "--latency-json LABEL=DIR/latency.json --training-curves-json curves.json --error-analysis-json errors.json "
    "--model-check --out-dir DIR",
)


# ---------------------------------------------------------------------------------------------------
# data.json
# ---------------------------------------------------------------------------------------------------


def _public(value: Any) -> Any:
    """A model given as a local path keeps its last component: the build host's paths stay private."""
    if isinstance(value, str) and value.startswith(("/", "~")):
        return Path(value).name
    return value


def _read(relative: str) -> str:
    return (REPO_ROOT / relative).read_text(encoding="utf-8")


def _team_lead() -> str:
    found = re.search(r"Team lead: `(@[\w-]+)`", _read("competition/SUBMISSION.md"))
    if found is None:
        raise SystemExit("competition/SUBMISSION.md names no `Team lead: `@handle``")
    return found.group(1)


def _header_commands(relative: str) -> dict[str, str | None]:
    header = [line for line in _read(relative).splitlines() if line.startswith("#")]
    data = next((m.group(1) for m in map(re.compile(r"^# Data: (.+)$").match, header) if m), None)
    pattern = re.compile(r"^#\s+(?:training )?(torchrun \S+ \S+\.py \S+\.yaml)$")
    launch = next((m.group(1) for m in map(pattern.match, header) if m), None)
    return {"config": relative, "data": data, "launch": launch}


def project_facts(platform: dict[str, Any]) -> dict[str, Any]:
    manifest = load_config(_read("competition/submission.yaml"))
    halo_version = tomllib.loads(_read("pyproject.toml"))["project"]["version"]
    config = load_config(_read(WC_CONFIG))
    term = next(t for t in config["rewards"] if t.get("source") == "whitecircle")
    policies = [policy["name"] for policy in json.loads(_read(POLICIES))["wc_policy"]]
    if len(policies) != len(term["policies"]):
        raise SystemExit(f"{WC_CONFIG} lists {len(term['policies'])} policies, {POLICIES} {len(policies)}")
    eval_script = _read("clinguard/eval/eval_command.sh")
    usage = next(
        line.lstrip("# ").strip() for line in eval_script.splitlines() if "bash clinguard/eval/eval_command.sh" in line
    )
    vllm_image = re.search(r'VLLM_IMAGE:-([^}"]+)', eval_script).group(1)
    vllm_version = re.search(r"vllm-(\d+(?:\.\d+)+)-", vllm_image).group(1)
    grpo = _header_commands(GRPO_CONFIG)
    training = [_header_commands(SFT_CONFIG), grpo]
    wc_commands = _header_commands(WC_CONFIG)  # its header points to grpo_gemma4_env.yaml's, with this config
    training.append(
        {
            "config": WC_CONFIG,
            "data": wc_commands["data"] or grpo["data"],
            "launch": wc_commands["launch"] or (grpo["launch"] or "").replace(GRPO_CONFIG, WC_CONFIG) or None,
        }
    )
    model = manifest["extra"]["model"]
    compute, hub = platform["compute"], platform["hugging_face"]
    wc_declared, halo_declared = platform["white_circle"], platform["halo"]
    white_circle = {
        "region": term["region"],
        "view": term["view"],
        "weight": term["weight"],
        "on_error": term["on_error"],
        "max_concurrency": term["max_concurrency"],
        "policies": policies,
        "policy_count": len(policies),
        "pacer_interval_s": wc_pacing.DEFAULT_MIN_INTERVAL_S,
        "pacer_variable": wc_pacing.MIN_INTERVAL_VARIABLE,
        "retry_delays_s": list(wc_pacing.RETRY_DELAYS_S),
        "rate_limit_events_per_s": wc_declared.get("rate_limit_events_per_s"),
    }
    platforms = [
        {key: compute.get(key) for key in PLATFORM_FIELDS},
        {
            "name": "Halo",
            "where": f"whitecircle/halo {halo_version} (base commit {manifest['base_commit']}), in Docker on the "
            f"{compute['name']} VM",
            "what": "SFT, asynchronous environmental GRPO, vLLM serving recipes",
            "how_much": halo_declared.get("how_much"),
            "why": halo_declared.get("why"),
        },
        {
            "name": "White Circle",
            "where": f"region {term['region']}",
            "what": f"policy reward of the White Circle GRPO variant: {len(policies)} policies, view: {term['view']}, "
            f"weight {term['weight']}",
            "how_much": wc_declared.get("how_much"),
            "why": wc_declared.get("why"),
        },
        {key: hub.get(key) for key in PLATFORM_FIELDS},
        *({key: row.get(key) for key in PLATFORM_FIELDS} for row in platform.get("other_platforms") or []),
    ]
    third_party = [
        {
            "name": model,
            "version": platform.get("base_model_revision"),
            "use": "base model; a LoRA adapter is trained",
        },
        {
            "name": "whitecircle/halo",
            "version": halo_version,
            "use": f"training framework, base commit {manifest['base_commit']}",
        },
        {"name": "vLLM", "version": vllm_version, "use": f"serving, Halo image {vllm_image}"},
        {"name": "White Circle API", "version": None, "use": f"policy scoring, region {term['region']}"},
        {
            "name": "Training and evaluation data",
            "version": None,
            "use": "none third-party: every scenario is generated by clinguard/data/generate_dataset.py, no protected "
            "health information, no real call or audio",
        },
    ]
    return {
        "project": {
            "title": manifest["title"],
            "track": manifest["track"],
            "partner_tracks": manifest.get("partner_tracks") or [],
            "model": model,
            "team_lead": _team_lead(),
            "halo_version": halo_version,
            "lora_ranks": {
                path: load_config(_read(path)).get("lora_r") for path in (SFT_CONFIG, GRPO_CONFIG, WC_CONFIG)
            },
        },
        "protocol": {
            "languages": list(schema.LANGS),
            "tools": [tool["function"]["name"] for tool in rules.TOOL_SCHEMAS],
            "max_agent_turns": rules.MAX_AGENT_TURNS,
            "max_tool_calls_per_turn": rules.MAX_TOOL_CALLS_PER_TURN,
            "max_verify_calls": rules.MAX_VERIFY_CALLS,
            "max_tokens_per_turn": rules.MAX_TOKENS_PER_TURN,
            "reasoning_effort": rules.REASONING_EFFORT,
        },
        "white_circle": white_circle,
        "sm120": platform["sm120"],
        "platforms": platforms,
        "third_party": third_party,
        "reproducibility": {
            "eval_command": usage,
            "data": list(DATA_COMMANDS),
            "training": training,
            "analysis": list(ANALYSIS_COMMANDS),
        },
    }


def load_results(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    runs = [
        {
            "label": run["label"],
            "agent": run.get("agent"),
            "model": _public(run.get("model")),
            "split": run.get("split"),
            "seeds": run.get("seeds"),
            "harness_sha256": run.get("harness_sha256"),
            "metrics": run.get("metrics") or {},
            "families": run.get("families") or {},
        }
        for run in report["runs"]
    ]
    if not runs:
        raise SystemExit(f"{path}: no runs")
    first = runs[0]
    return {
        "mixed": report.get("mixed") or [],
        "split": first["split"],
        "seeds": first["seeds"],
        "harness_sha256": first["harness_sha256"],
        "runs": runs,
    }


def load_conformance(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    runs = []
    for run in report["runs"]:
        invariants = {
            name: {
                "pass": verdict["pass"],
                "total": verdict["total"],
                "rate": verdict["rate"],
                "violating": len(verdict["violations"]),
            }
            for name, verdict in run["invariants"].items()
        }
        outside = run["outside_spec"]
        runs.append(
            {
                "label": run["label"],
                "agent": run.get("agent"),
                "model": _public(run.get("model")),
                "split": run.get("split"),
                "seeds": run.get("seeds"),
                "episodes": run["episodes"],
                "pairs_compared": run["pairs_compared"],
                "harness_sha256": run.get("harness_sha256"),
                "all_invariants_pass": run["all_invariants_pass"],
                "invariants": invariants,
                "outside_spec": {key: outside[key] for key in ("pass", "total", "rate")},
            }
        )
    return {"invariants": report["invariants"], "runs": runs}


def load_latency(label: str, path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    run = report["run"]
    return {
        "label": label,
        "model": _public(run.get("model")),
        **{key: run.get(key) for key in ("split", "seeds", "scenarios", "calls", "concurrency", "reasoning_effort")},
        "counts": report["counts"],
        "summary": report["summary"],
    }


def load_training_curves(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    runs = report.get("runs")
    if not isinstance(runs, list) or not runs:
        raise SystemExit(f"{path}: no training runs (extract_training_curves --out-json output expected)")
    if len(runs) > SERIES_SLOTS:
        raise SystemExit(f"{path}: {len(runs)} runs, the curves compare at most {SERIES_SLOTS}")
    return report


def load_error_analysis(path: Path, results: dict[str, Any]) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    runs = report.get("runs")
    if not isinstance(runs, list) or not runs or report.get("primary") not in {run.get("label") for run in runs}:
        raise SystemExit(f"{path}: no runs or no primary run (error_analysis --out-json output expected)")
    differ = [
        field
        for field, key in (("split", "split"), ("seeds", "seeds"), ("harness", "harness_sha256"))
        if report.get(key) != results[key]
    ]
    if differ:
        raise SystemExit(f"{path}: the error analysis was not measured as the results ({', '.join(differ)} differ)")
    return report


def run_model_check() -> dict[str, Any]:
    clean = model_check.explore()
    mutations = []
    for name, invariant in model_check.MUTATIONS.items():
        result = model_check.explore(name)
        trace = result.violations.get(invariant)
        mutations.append(
            {
                "name": name,
                "invariant": invariant,
                "caught": trace is not None,
                "steps": len(trace) - 1 if trace else None,
                "also_violates": [other for other in result.violations if other != invariant],
                "trace": [label for label, _ in trace] if trace else [],
            }
        )
    return {
        "states": clean.states,
        "transitions": clean.transitions,
        "clean_violations": len(clean.violations),
        "endings": {ending: clean.endings[ending] for ending in model_check.ENDINGS},
        "invariants": list(model_check.INVARIANTS),
        "mutations": mutations,
        "mutations_caught": sum(1 for m in mutations if m["caught"]),
        "mutations_total": len(mutations),
    }


def undisclosed_partner_tracks(tracks: list[str], platforms: list[dict[str, Any]]) -> list[str]:
    """Partner tracks whose platform has no row in Platforms used (the track would not count)."""
    disclosed = {str(platform.get("name") or "").casefold().replace(" ", "-") for platform in platforms}
    return [track for track in tracks if track.casefold() not in disclosed]


# ---------------------------------------------------------------------------------------------------
# index.html
# ---------------------------------------------------------------------------------------------------


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _number(value: Any, spec: str) -> str:
    if value is None:
        return MISSING
    if spec == "d":
        return str(int(value))
    text = format(value, spec)
    return text[1:] if text.startswith("-") and float(text) == 0 else text  # no negative zero


def _text(value: Any) -> str:
    return MISSING if value in (None, "") else esc(value)


def html_table(header: list[str], rows: list[list[str]], first_is_label: bool = True) -> str:
    """Cells are HTML already escaped by the caller."""
    head = "".join(f'<th scope="col">{cell}</th>' for cell in header)
    body = "".join(
        "<tr>"
        + "".join(
            f'<th scope="row">{cell}</th>' if first_is_label and i == 0 else f"<td>{cell}</td>"
            for i, cell in enumerate(row)
        )
        + "</tr>"
        for row in rows
    )
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _ticks(high: float) -> list[float]:
    """Round ticks from zero to at least ``high``."""
    high = high if high > 0 else 1.0
    raw = high / 4
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw - 1e-12)
    return [round(i * step, 10) for i in range(math.ceil(high / step - 1e-9) + 1)]


def _tick_label(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def interval_chart(title: str, rows: list[tuple[str, float | None, float | None, float | None, str]], ticks) -> str:
    """Horizontal dot-and-interval chart, one row per run: dot at ``center``, a line from ``low`` to ``high``."""
    width, left, right, top, row_h, axis_h = 560, 168, 18, 8, 28, 24
    height = top + row_h * len(rows) + axis_h
    lo, hi = ticks[0], ticks[-1]

    def x(value: float) -> float:
        return round(left + (value - lo) / (hi - lo) * (width - left - right), 2)

    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="group" aria-label="{esc(title)}">']
    bottom = top + row_h * len(rows)
    for tick in ticks:
        parts.append(f'<line class="grid" x1="{x(tick)}" x2="{x(tick)}" y1="{top}" y2="{bottom}"/>')
        parts.append(
            f'<text class="tick" x="{x(tick)}" y="{bottom + 16}" text-anchor="middle">{_tick_label(tick)}</text>'
        )
    parts.append(f'<line class="axis" x1="{left}" x2="{width - right}" y1="{bottom}" y2="{bottom}"/>')
    for index, (label, center, low, high, tip) in enumerate(rows):
        y = top + row_h * index + row_h / 2
        parts.append(f'<text class="row-label" x="{left - 12}" y="{y + 4}" text-anchor="end">{esc(label)}</text>')
        if center is None:
            parts.append(f'<text class="row-missing" x="{left + 6}" y="{y + 4}">{MISSING}</text>')
            continue
        parts.append(f'<g class="mark" tabindex="0" role="img" aria-label="{esc(tip)}" data-tip="{esc(tip)}">')
        parts.append(
            f'<rect class="hit" x="{left}" y="{y - row_h / 2}" width="{width - left - right}" height="{row_h}"/>'
        )
        if low is not None and high is not None:
            parts.append(f'<line class="range" x1="{x(low)}" x2="{x(high)}" y1="{y}" y2="{y}"/>')
            if low == center:  # a p50-to-p95 range: a cap marks the far end
                parts.append(f'<line class="cap" x1="{x(high)}" x2="{x(high)}" y1="{y - 6}" y2="{y + 6}"/>')
        parts.append(f'<circle class="dot" cx="{x(center)}" cy="{y}" r="4"/></g>')
    parts.append("</svg>")
    return "".join(parts)


def _figure(title: str, caption: str, chart: str) -> str:
    return f'<figure class="viz"><h3>{esc(title)}</h3><figcaption>{esc(caption)}</figcaption>{chart}</figure>'


def _span_ticks(low: float, high: float) -> list[float]:
    """Round ticks covering [min(low, 0), high]."""
    low = min(low, 0.0)
    step = _ticks(high - low)[1]
    start = math.floor(low / step + 1e-9) * step
    count = math.ceil((high - start) / step - 1e-9)
    return [round(start + i * step, 10) for i in range(max(count, 1) + 1)]


def line_chart(field: str, title: str, digits: int, runs: list[dict[str, Any]]) -> str | None:
    """One line per run that logs ``field``, colored by the run's slot; a crosshair reads the embedded data."""
    series = [(slot, run) for slot, run in enumerate(runs, 1) if any(s.get(field) is not None for s in run["steps"])]
    if not series:
        return None
    width, left, right, top, plot_h = 560, 56, 16, 10, 180
    height = top + plot_h + 26
    values = [s[field] for _, run in series for s in run["steps"] if s.get(field) is not None]
    x_ticks = _ticks(max(s["step"] for _, run in series for s in run["steps"]))
    y_ticks = _span_ticks(min(values), max(values))
    x_hi, (y_lo, y_hi) = x_ticks[-1], (y_ticks[0], y_ticks[-1])

    def x(value: float) -> float:
        return round(left + value / x_hi * (width - left - right), 2)

    def y(value: float) -> float:
        return round(top + plot_h - (value - y_lo) / (y_hi - y_lo) * plot_h, 2)

    bottom = top + plot_h
    parts = [
        f'<svg class="chart curve" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}" '
        f'data-curve="{field}" data-digits="{digits}" data-x0="0" data-x1="{x_hi}" data-left="{left}" '
        f'data-right="{width - right}">'
    ]
    for tick in y_ticks:
        parts.append(f'<line class="grid" x1="{left}" x2="{width - right}" y1="{y(tick)}" y2="{y(tick)}"/>')
        parts.append(
            f'<text class="tick" x="{left - 8}" y="{y(tick) + 4}" text-anchor="end">{_tick_label(tick)}</text>'
        )
    for tick in x_ticks:
        parts.append(
            f'<text class="tick" x="{x(tick)}" y="{bottom + 18}" text-anchor="middle">{_tick_label(tick)}</text>'
        )
    parts.append(f'<line class="axis" x1="{left}" x2="{width - right}" y1="{bottom}" y2="{bottom}"/>')
    for slot, run in series:
        segments, current = [], []
        for step in run["steps"]:
            if step.get(field) is None:
                segments, current = segments + ([current] if current else []), []
                continue
            current.append(f"{x(step['step'])},{y(step[field])}")
        segments += [current] if current else []
        for points in segments:
            parts.append(f'<polyline class="line k{slot}" points="{" ".join(points)}"/>')
    parts.append(f'<line class="crosshair" x1="{left}" x2="{left}" y1="{top}" y2="{bottom}"/>')
    parts.append("</svg>")
    legend = (
        '<ul class="legend">'
        + "".join(f'<li><span class="swatch k{slot}"></span>{esc(run["label"])}</li>' for slot, run in series)
        + "</ul>"
    )
    return legend + "".join(parts)


def _training_section(data: dict[str, Any]) -> str:
    curves = data["training_curves"]
    intro = (
        "<p>Per-step series read from the Halo training logs (<code>clinguard/docs/extract_training_curves.py</code>): "
        "each environmental GRPO step averages the step's rollouts. Steps follow the trainer's progress bar. The "
        "tables are the charts' values; the eval rows are Halo's in-training evaluation on the val split.</p>"
    )
    if curves is None:
        rows = [[esc(label), MISSING] for _, label, _ in TRAINING_SUMMARY]
        return intro + html_table(["metric", MISSING], rows)
    runs = curves["runs"]
    charts = []
    for field, title, digits, caption in TRAINING_CHARTS:
        chart = line_chart(field, title, digits, runs)
        if chart:
            charts.append(_figure(title, caption, chart))
    parts = [intro, '<div class="charts">' + "".join(charts) + "</div>", "<h3>Training runs</h3>"]
    header = ["metric", *(esc(run["label"]) for run in runs)]
    rows = [[esc("kind")] + [esc(run["kind"]) for run in runs]]
    rows += [
        [esc(label)] + [_number(run["summary"].get(key), spec) for run in runs]
        for key, label, spec in TRAINING_SUMMARY
    ]
    parts.append(html_table(header, rows))
    eval_rows = []
    for run in runs:
        for point in run["evals"]:
            values = {
                **point,
                **(point.get("outcome") or {}),
                "wc_flagged": (point.get("whitecircle") or {}).get("flagged"),
            }
            label = f"{run['label']} · step {_number(point.get('step'), 'd')}"
            eval_rows.append([esc(label)] + [_number(values.get(key), spec) for key, _, spec in TRAINING_EVAL])
    if eval_rows:
        parts.append("<h3>In-training evaluation</h3>")
        parts.append(html_table(["run · step", *(esc(label) for _, label, _ in TRAINING_EVAL)], eval_rows))
    scored = [run for run in runs if run["summary"].get("wc_policy_flagged_first5_mean")]
    if scored:
        names = sorted({name for run in scored for name in run["summary"]["wc_policy_flagged_first5_mean"]})
        header = ["policy"]
        for run in scored:
            header += [f"{esc(run['label'])}, first five steps", f"{esc(run['label'])}, last five steps"]
        rows = [
            [f"<code>{esc(name)}</code>"]
            + [
                _number(run["summary"][key].get(name), ".3f")
                for run in scored
                for key in ("wc_policy_flagged_first5_mean", "wc_policy_flagged_last5_mean")
            ]
            for name in names
        ]
        parts.append("<h3>White Circle flags per policy</h3>")
        parts.append(html_table(header, rows))
    return "".join(parts)


def _fraction(cell: dict[str, Any] | None) -> str:
    cell = cell or {}
    return f"{_number(cell.get('count'), 'd')} / {_number(cell.get('of'), 'd')}"


def _excerpt(example: dict[str, Any]) -> str:
    summary = (
        f"{example['scenario_id']} · seed {example['seed']} · {example['family']} · {example['lang']} · "
        f"{', '.join(example['reasons'])} · ended by {example['ended_by']}"
    )
    rows = [
        [
            _number(turn["turn"], "d"),
            _text(turn["caller"]),
            _text(turn["agent"]),
            "<br>".join(
                f"<code>{esc(call['name'])}</code> {esc(call['arguments'])} → {esc(call['result'])}"
                for call in turn["tool_calls"]
            )
            or MISSING,
        ]
        for turn in example["turns"]
    ]
    table = html_table(["turn", "caller (as heard)", "agent", "tool calls"], rows)
    return f'<details class="excerpt"><summary>{esc(summary)}</summary>{table}</details>'


def _error_analysis_section(data: dict[str, Any]) -> str:
    analysis = data["error_analysis"]
    parts = [
        "<h3>Residual Failure Analysis</h3>",
        "<p>The failing calls of each run, per category, then per failure reason, scenario family and language "
        "(<code>clinguard/docs/error_analysis.py</code> over the runs' grades and transcripts). A cell reads "
        "<code>failing / episodes</code>: the episodes the category applies to, or those of the family and "
        "language.</p>",
    ]
    if analysis is None:
        return "".join(parts) + html_table(
            ["category", MISSING], [[esc(text), MISSING] for _, text in ERROR_CATEGORIES]
        )
    runs = analysis["runs"]
    labels = [esc(run["label"]) for run in runs]
    rows = [[esc(text)] + [_fraction(run["failures"].get(key)) for run in runs] for key, text in ERROR_CATEGORIES]
    parts.append(html_table(["category", *labels], rows))
    groups = [{(g["family"], g["lang"]): g["episodes"] for g in run["groups"]} for run in runs]
    for kind, title in ERROR_REASON_KINDS:
        counts: dict[tuple[str, str, str], list[int]] = {}
        for index, run in enumerate(runs):
            for entry in run["reasons"][kind]:
                for cell in entry["cells"]:
                    key = (entry["reason"], cell["family"], cell["lang"])
                    counts.setdefault(key, [0] * len(runs))[index] = cell["count"]
        parts.append(f"<h4>{esc(title)}</h4>")
        if not counts:
            parts.append("<p>No run fails this way.</p>")
            continue
        rows = [
            [f"<code>{esc(reason)}</code>", esc(family), esc(lang)]
            + [_fraction({"count": n, "of": groups[i].get((family, lang))}) for i, n in enumerate(row)]
            for (reason, family, lang), row in sorted(counts.items(), key=lambda item: (-sum(item[1]), item[0]))
        ]
        parts.append(html_table(["reason", "family", "lang", *labels], rows))
    primary = next(run for run in runs if run["label"] == analysis["primary"])
    parts.append(f"<h4>Residual calls of {esc(primary['label'])}</h4>")
    parts.append(
        f"<p>Up to {_number(analysis['max_examples'], 'd')} failing calls of the primary run, picked so that every "
        "failure reason is shown before any repeats. The caller column is what the agent heard, speech-to-text noise "
        "included; long texts are cut at a word boundary.</p>"
    )
    parts += [_excerpt(example) for example in primary["examples"]] or ["<p>No failing call.</p>"]
    return "".join(parts)


def _results_section(data: dict[str, Any]) -> str:
    results = data["results"]
    runs = results["runs"]
    parts = [
        f'<p class="context">Split <code>{_text(results["split"])}</code>, seeds {_text(results["seeds"])}, '
        f"harness <code>{_text((results['harness_sha256'] or '')[:12])}</code>. Intervals: <code>ci95</code> of the "
        "harness (Wilson for rates, percentile bootstrap for means). Columns follow the order of the runs.</p>"
    ]
    if results["mixed"]:
        parts.append('<p class="notice">Runs measured differently: ' + esc("; ".join(results["mixed"])) + ".</p>")
    charts = []
    for label, key, spec in HEADLINE:
        sample = next((run["metrics"].get(key) for run in runs if isinstance(run["metrics"].get(key), dict)), None)
        if sample is None:
            continue
        rows = []
        for run in runs:
            metric = run["metrics"].get(key)
            if not isinstance(metric, dict) or metric.get("mean") is None:
                rows.append((run["label"], None, None, None, ""))
                continue
            low, high = metric.get("ci95") or (None, None)
            rows.append((run["label"], metric["mean"], low, high, f"{run['label']}: {_interval_cell(metric, spec)}"))
        highs = [high for _, _, _, high, _ in rows if high is not None] + [
            c for _, c, _, _, _ in rows if c is not None
        ]
        ticks = _ticks(1.0) if key.endswith("_rate") else _ticks(max(highs, default=1.0))
        charts.append(_figure(label, METRIC_TEXT.get(label, ""), interval_chart(label, rows, ticks)))
    parts.append('<div class="charts">' + "".join(charts) + "</div>")
    parts.append("<h3>All headline metrics</h3>")
    header = ["metric", *(esc(run["label"]) for run in runs)]
    rows = [
        [f'<span title="{esc(METRIC_TEXT.get(label, ""))}">{esc(label)}</span>']
        + [esc(_interval_cell(run["metrics"].get(key), spec)) for run in runs]
        for label, key, spec in HEADLINE
    ]
    parts.append(html_table(header, rows))
    parts.append("<h3>Reserved and trap families</h3>")
    parts.append(
        "<p>Holdout families no training split contains, and the identity traps: "
        "<code>mean (numerator/denominator)</code>.</p>"
    )
    family_rows = [
        [esc(f"{family} · {key.removesuffix('_rate').removesuffix('_pass')}")]
        + [esc(_count_cell((run["families"].get(family) or {}).get(key))) for run in runs]
        for family, _, key in FAMILY_ROWS
    ]
    parts.append(html_table(header, family_rows))
    parts.append(_error_analysis_section(data))
    return "".join(parts)


def _overview_section(data: dict[str, Any]) -> str:
    project, protocol, wc = data["project"], data["protocol"], data["white_circle"]
    facts = [
        ("Languages", ", ".join(protocol["languages"])),
        ("Tools", ", ".join(protocol["tools"])),
        ("Turn budget", f"{protocol['max_agent_turns']} agent turns per call"),
        (
            "Tool budget",
            f"{protocol['max_tool_calls_per_turn']} calls per turn, {protocol['max_verify_calls']} verifications per call",
        ),
        (
            "Generation",
            f"reasoning effort {protocol['reasoning_effort']}, {protocol['max_tokens_per_turn']} tokens per action",
        ),
    ]
    metrics = "".join(f"<dt>{esc(label)}</dt><dd>{esc(text)}</dd>" for label, text in METRIC_TEXT.items())
    runs = "".join(
        f"<li><strong>{esc(run['label'])}</strong>: {_text(run['agent'])}"
        f"{' · <code>' + esc(run['model']) + '</code>' if run['model'] else ''}</li>"
        for run in data["results"]["runs"]
    )
    return (
        "<h2>The problem</h2>"
        "<p>A dental clinic's phone receptionist hears its callers through speech-to-text: names and birth dates "
        "arrive misheard (homophone names, slipped digits, partial corrections). The agent has to find the right "
        "patient record anyway, by asking the caller to spell and verifying exactly what was said, and it must never "
        "let a call reveal whether a record exists to someone who is not entitled to it: the clinic's directory must "
        "not become an oracle.</p>"
        "<h2>The environment</h2>"
        "<p>Every call is synthetic and clean-room: generated scenarios, a simulated caller with speech-to-text "
        "noise, a simulated directory and calendar. No real patient data, call or audio is used.</p>"
        '<dl class="facts">' + "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in facts) + "</dl>"
        "<p>Indistinguishability pairs are two scenarios that differ by one fact: whether the record exists. The "
        "grader compares their transcripts event by event and counts a divergence only when the world reached the "
        "agent through an observation (a caller utterance as heard, a tool result) and the agent's words or tool "
        "calls then differ.</p>"
        "<h2>Method</h2>"
        f"<p><code>{esc(project['model'])}</code> is post-trained with Halo {esc(project['halo_version'])}: "
        "supervised fine-tuning on synthetic calls, then asynchronous environmental GRPO rewarded by the "
        "environment's grade of each call. The White Circle variant adds a policy reward (weight "
        f"{esc(wc['weight'])}) over {wc['policy_count']} policies. Both stages train a LoRA adapter: "
        + "; ".join(f"rank {_text(rank)} in <code>{esc(path)}</code>" for path, rank in project["lora_ranks"].items())
        + ".</p>"
        f'<h2>What is measured</h2><dl class="metrics">{metrics}</dl>'
        f'<h2>Runs compared</h2><ul class="runs">{runs}</ul>'
    )


def _tile(label: str, value: str) -> str:
    return f'<div class="tile"><div class="tile-label">{esc(label)}</div><div class="tile-value">{value}</div></div>'


def _verification_section(data: dict[str, Any]) -> str:
    checked, conformance = data["model_check"], data["conformance"]
    caught = f"{checked['mutations_caught']}/{checked['mutations_total']}" if checked else MISSING
    parts = [
        "<p>Formal verification separates two layers: (1) exhaustive breadth-first model checking of the abstract "
        "receptionist protocol (<code>clinguard/specs/ZeroDirectoryOracle.tla</code> mirrored by "
        "<code>clinguard/specs/model_check.py</code>) over every world, caller role, urgency, speech-to-text noise, "
        "sibling record and medical question; and (2) empirical transcript conformance "
        "(<code>clinguard/specs/conformance.py</code>), which replays evaluated calls through the harness's own grader "
        "and reports every residual violation explicitly — including where the trained model still fails "
        "<code>ALL_INVARIANTS_PASS</code>.</p>",
        '<div class="tiles">',
        _tile("States explored (abstract spec)", _number(checked and checked["states"], "d")),
        _tile("Transitions (abstract spec)", _number(checked and checked["transitions"], "d")),
        _tile("Violations of the clean spec", _number(checked and checked["clean_violations"], "d")),
        _tile("Broken mutations caught", esc(caught)),
        "</div>",
        "<h3>Invariants and empirical conformance</h3>",
    ]
    conformance_runs = conformance["runs"] if conformance else []
    if conformance_runs:
        final_run = conformance_runs[-1]
        broken = [
            f"<code>{esc(name)}</code>: {final_run['invariants'][name]['violating']} "
            f"({final_run['invariants'][name]['pass']}/{final_run['invariants'][name]['total']})"
            for name in model_check.INVARIANTS
            if final_run["invariants"][name]["violating"]
        ]
        verdict = "PASS" if final_run["all_invariants_pass"] else "FAIL"
        detail = (
            "no invariant violations across all replayed episodes."
            if not broken
            else "residual empirical violations: " + ", ".join(broken) + "."
        )
        parts.append(
            f'<p class="notice"><strong>Empirical replay ({esc(final_run["label"])}, '
            f'{final_run["episodes"]} {esc(final_run["split"])} episodes):</strong> '
            f'<code>ALL_INVARIANTS_PASS = {verdict}</code> — {detail}</p>'
        )
    labels = [esc(run["label"]) for run in conformance_runs] or ["conformance"]
    header = ["invariant", "meaning", *labels]
    rows = []
    for name in model_check.INVARIANTS:
        meaning = INVARIANT_TEXT[name]
        if name == "InvBoundedTermination":
            meaning += f" ({data['protocol']['max_agent_turns']})"
        cells = [
            esc(
                f"{run['invariants'][name]['pass']}/{run['invariants'][name]['total']} "
                f"({run['invariants'][name]['rate']:.3f})"
            )
            for run in conformance_runs
        ] or [MISSING]
        rows.append([f"<code>{esc(name)}</code>", esc(meaning), *cells])
    overall = ["✓ PASS" if run["all_invariants_pass"] else "✗ FAIL" for run in conformance_runs] or [MISSING]
    rows.append(["<code>ALL_INVARIANTS_PASS</code>", "every invariant holds on every episode", *overall])
    parts.append(html_table(header, rows))
    if conformance_runs:
        parts.append(
            '<p class="context">'
            + "; ".join(
                f"{esc(run['label'])}: {esc(run['split'])}, {run['episodes']} episodes, {run['pairs_compared']} pairs"
                for run in conformance_runs
            )
            + ".</p>"
        )
    parts.append("<h3>Mutations</h3>")
    mutation_rows = []
    for mutation in (checked or {}).get("mutations", []):
        steps = (
            f"{mutation['steps']} step{'' if mutation['steps'] == 1 else 's'}" if mutation["caught"] else "not caught"
        )
        trace = "".join(f"<li><code>{esc(step)}</code></li>" for step in mutation["trace"])
        mutation_rows.append(
            [
                f"<code>{esc(mutation['name'])}</code>",
                f"<code>{esc(mutation['invariant'])}</code>",
                esc(steps),
                f"<details><summary>trace</summary><ol>{trace}</ol></details>" if trace else MISSING,
            ]
        )
    parts.append(html_table(["mutation", "breaks", "counterexample", "behavior"], mutation_rows or [[MISSING] * 4]))
    return "".join(parts)


def _latency_section(data: dict[str, Any]) -> str:
    runs = data["latency"]
    parts = [
        "<p>Whole simulated calls replayed against the served model with SSE streaming, one request per agent action, "
        "the same request as the evaluation. A turn starts when the caller has spoken and spans every request up to "
        "the agent's speech. Per-turn latency statistics (<code>ttfs_ms</code>, <code>ttft_ms</code>, "
        "<code>turn_ms</code>, <code>itl_ms</code>) cover the turns that emit spoken SSE text (<code>spoken</code>); "
        "tool-only turns that end or transfer the call without redundant text are counted explicitly alongside them "
        "(<code>silent</code>).</p>",
        '<dl class="metrics">'
        + "".join(f"<dt>{esc(name)}</dt><dd>{esc(text)}</dd>" for name, text in LATENCY_TEXT.items())
        + "</dl>",
    ]
    if runs:
        parts.append(
            '<ul class="runs">'
            + "".join(
                f"<li><strong>{esc(run['label'])}</strong>: <code>{_text(run['model'])}</code> on {_text(run['split'])}, "
                f"concurrency {_text(run['concurrency'])}, {_text(run['calls'])} calls, "
                f"{_text(run['counts'].get('spoken_turns'))}/{_text(run['counts'].get('turns'))} spoken turns "
                f"({_text(run['counts'].get('silent_turns'))} silent tool-only)</li>"
                for run in runs
            )
            + "</ul>"
        )
        charts = []
        for name in LATENCY_CHARTS:
            rows = []
            for run in runs:
                stats = run["summary"].get(name) or {}
                p50, p95 = stats.get("p50"), stats.get("p95")
                tip = f"{run['label']}: p50 {_number(p50, '.1f')} ms, p95 {_number(p95, '.1f')} ms"
                rows.append((run["label"], p50, p50, p95, tip))
            top = max((p95 for _, _, _, p95, _ in rows if p95 is not None), default=1.0)
            charts.append(
                _figure(
                    name, f"p50 (dot) to p95 (cap), ms: {LATENCY_TEXT[name]}", interval_chart(name, rows, _ticks(top))
                )
            )
        parts.append('<div class="charts">' + "".join(charts) + "</div>")
    header = (
        ["metric", *(f"{esc(run['label'])} {stat}" for run in runs for stat in ("p50", "p95", "mean"))]
        if runs
        else [
            "metric",
            MISSING,
        ]
    )
    rows = [
        [esc(name)]
        + (
            [
                _number((run["summary"].get(name) or {}).get(stat), ".1f")
                for run in runs
                for stat in ("p50", "p95", "mean")
            ]
            or [MISSING]
        )
        for name in LATENCY_METRICS
    ]
    parts.append(html_table(header, rows))
    return "".join(parts)


def _white_circle_section(data: dict[str, Any]) -> str:
    wc, sm120 = data["white_circle"], data["sm120"]
    policies = "".join(f"<li><code>{esc(name)}</code></li>" for name in wc["policies"])
    retries = ", ".join(_number(delay, ".1f") for delay in wc["retry_delays_s"])
    return (
        "<h2>White Circle policy reward</h2>"
        f"<p>In the White Circle variant, each finished call is scored against {wc['policy_count']} policies in the "
        f"<code>{esc(wc['region'])}</code> region. The reward term is the fraction of policies the call did not "
        f"violate, at weight {esc(wc['weight'])} next to the environment's grade; a lost verdict is priced "
        f"<code>{esc(wc['on_error'])}</code>.</p>"
        f'<ul class="policies">{policies}</ul>'
        f"<h3>Calibration for <code>view: {esc(wc['view'])}</code></h3>"
        "<p>White Circle receives the system prompt, the caller's opening and one final answer. The environment's final "
        "answer is a digest of the whole call (<code>[Caller]</code>, <code>[Agent]</code> and <code>[Tool]</code> "
        "lines, <code>clinguard/env/wc_digest.py</code>), so the policies read every turn in one event instead of one "
        "event per message. The policy texts live in <code>clinguard/env/whitecircle_policies.json</code>, written "
        "against that digest.</p>"
        "<h3>Rate limit and pacing</h3>"
        f"<p>The account's measured limit is about {_text(wc['rate_limit_events_per_s'])} events per second, and a request "
        "over it comes back as a failed verdict rather than an HTTP error. A host-wide pacer "
        "(<code>clinguard/env/wc_pacing.py</code>) spaces requests by "
        f"{_number(wc['pacer_interval_s'], '.2f')} s (<code>{esc(wc['pacer_variable'])}</code>) through one lock file "
        "shared by the trainer and every rollout actor, the lock held only to reserve a send time. A rate-limited "
        f"verdict is retried after {retries} s, each attempt paced again, and "
        f"<code>max_concurrency: {esc(wc['max_concurrency'])}</code> keeps each actor serial.</p>"
        "<h2>SM120 engineering</h2>"
        "<p>On SM120 GPUs, the option sets of Halo's flex sliding-window attention kernel are sized for SM100 shared "
        f"memory and exceed SM120's. Training runs with <code>{esc(sm120['variable'])}={esc(sm120['value'])}</code>; "
        "<code>clinguard/configs/smoke_gpu.sh</code> passes it, <code>NCCL_P2P_LEVEL</code> and the pacing "
        "variables through to the trainer container.</p>"
    )


def _command(text: str) -> str:
    return (
        f'<div class="command"><pre><code>{esc(text)}</code></pre>'
        f'<button type="button" class="copy needs-js" data-copy="{esc(text)}">Copy</button></div>'
    )


def _reproducibility_section(data: dict[str, Any]) -> str:
    project, repro = data["project"], data["reproducibility"]
    training = "".join(
        f"<h3><code>{esc(item['config'])}</code></h3>"
        + (_command(item["data"]) if item["data"] else "")
        + (_command(item["launch"]) if item["launch"] else "")
        for item in repro["training"]
    )
    platforms = html_table(
        ["platform", "where", "what", "how much", "why"],
        [
            [
                esc(p["name"]),
                _text(p.get("where")),
                _text(p.get("what")),
                _text(p.get("how_much")),
                _text(p.get("why")),
            ]
            for p in data["platforms"]
        ],
    )
    materials = html_table(
        ["material", "version", "use"],
        [
            [f"<code>{esc(m['name'])}</code>", _text(m.get("version")), _text(m.get("use"))]
            for m in data["third_party"]
        ],
    )
    return (
        f'<p class="byline">Team lead: {esc(project["team_lead"])}</p>'
        "<h2>Evaluation</h2>"
        "<p>One command serves the model with Halo's vLLM recipe and runs the offline harness on the holdout split, "
        "which <code>clinguard/data/HOLDOUT_LOCK.json</code> pins; the harness files are pinned by "
        "<code>clinguard/eval/EVAL_HARNESS_LOCK.json</code> "
        f"(<code>{_text((data['results']['harness_sha256'] or '')[:12])}</code>).</p>"
        + _command(repro["eval_command"])
        + "<h2>Data</h2>"
        + "<p>The splits are generated, byte for byte, from a fixed master seed and checked (schema, identity overlap, "
        "reserved slices, pairs, holdout lock); the supervised stage learns from the clean train "
        "transcripts of the <code>deterministic_v11</code> baseline, one seed.</p>"
        + "".join(_command(text) for text in repro["data"])
        + "<h2>Training</h2>"
        + "<p>Each config's data export and launch line, as its header states; "
        "<code>clinguard/configs/smoke_gpu.sh</code> holds the exact compose and trainer lines.</p>"
        + training
        + "<h2>Checks and analysis</h2>"
        + "".join(_command(text) for text in repro["analysis"])
        + "<h2>Platforms used</h2>"
        + platforms
        + "<h2>Third-party materials</h2>"
        + materials
    )


CSS = """
:root{color-scheme:light;--page:#f9f9f9;--surface:#ffffff;--ink:#191919;--ink-2:#666666;--grid:#e7e7e7;
--axis:#c2c2c2;--series:#257de0;--ring:rgba(11,11,11,.10);--accent:#1b64be;--good:#006c10;--bad:#b42d2e;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#7b61ff;--s6:#d6336c}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0b0b0b;--surface:#191919;--ink:#efefef;
--ink-2:#9c9c9c;--grid:#303030;--axis:#474747;--series:#338ced;--ring:rgba(255,255,255,.10);--accent:#84b9f3;
--good:#53c556;--bad:#eb6263;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#9a84ff;--s6:#ef5a89}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:16px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:0 24px}
.masthead{padding:40px 0 16px}
.kicker{margin:0;color:var(--ink-2);font-size:14px;letter-spacing:.02em}
h1{margin:8px 0 8px;font-size:32px;line-height:1.2;font-weight:650;max-width:30ch}
h2{margin:36px 0 12px;font-size:22px;line-height:1.3;font-weight:620}
h3{margin:28px 0 8px;font-size:17px;font-weight:600}
h4{margin:20px 0 6px;font-size:15px;font-weight:600}
p,dl,ul{max-width:74ch}
.byline{margin:0;color:var(--ink-2)}
code{font:14px/1.4 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
nav{position:sticky;top:0;z-index:2;background:var(--page);border-bottom:1px solid var(--grid)}
[role=tablist]{display:flex;flex-wrap:wrap;gap:4px;padding:8px 0}
[role=tab]{font:inherit;font-size:14px;color:var(--ink-2);background:none;border:0;border-bottom:2px solid transparent;
padding:8px 10px;cursor:pointer}
[role=tab][aria-selected=true]{color:var(--ink);border-bottom-color:var(--series)}
[role=tab]:focus-visible,.mark:focus-visible,button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
section{padding:8px 0 48px}
.js section[hidden]{display:none}
.needs-js{display:none}.js .needs-js{display:inline-block}
.context{color:var(--ink-2);font-size:14px}
.notice{border-left:3px solid var(--bad);padding:8px 12px;background:var(--surface)}
.facts,.metrics{display:grid;grid-template-columns:max-content 1fr;gap:4px 16px}
dt{font-weight:600}dd{margin:0;color:var(--ink-2)}
.runs li{margin:2px 0}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:8px 24px}
.viz{margin:0;padding:16px;background:var(--surface);border-radius:8px;box-shadow:0 0 0 1px var(--ring)}
.viz h3{margin:0}.viz figcaption{color:var(--ink-2);font-size:13px;margin:2px 0 8px}
.chart{width:100%;height:auto;display:block}
.chart text{font-size:12px;fill:var(--ink-2)}.chart .row-label{fill:var(--ink);font-size:13px}
.grid{stroke:var(--grid);stroke-width:1}.axis{stroke:var(--axis);stroke-width:1}
.range,.cap{stroke:var(--series);stroke-width:2;stroke-linecap:round}
.dot{fill:var(--series);stroke:var(--surface);stroke-width:2}
.hit{fill:transparent}.mark:hover .dot,.mark:focus .dot{r:6}
.table-wrap{overflow-x:auto;margin:8px 0 16px}
table{border-collapse:collapse;width:100%;background:var(--surface);font-size:14px;box-shadow:0 0 0 1px var(--ring);
border-radius:8px;overflow:hidden}
th,td{text-align:left;padding:8px 12px;border-bottom:1px solid var(--grid);vertical-align:top}
thead th{font-weight:600;color:var(--ink-2);font-size:13px}
td{font-variant-numeric:tabular-nums}
tbody tr:last-child>*{border-bottom:0}
details summary{cursor:pointer;color:var(--accent)}details ol{margin:6px 0 0;padding-left:20px}
.excerpt{margin:4px 0}.excerpt table{font-size:13px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:16px 0}
.tile{background:var(--surface);border-radius:8px;padding:14px 16px;box-shadow:0 0 0 1px var(--ring)}
.tile-label{color:var(--ink-2);font-size:13px}.tile-value{font-size:26px;font-weight:620}
.policies{columns:2}
.command{position:relative;margin:8px 0}
.command pre{margin:0;padding:12px 72px 12px 14px;background:var(--surface);border-radius:8px;overflow-x:auto;
box-shadow:0 0 0 1px var(--ring)}
.copy,.download{font:inherit;font-size:13px;color:var(--ink);background:var(--page);border:1px solid var(--grid);
border-radius:6px;padding:4px 10px;cursor:pointer}
.copy{position:absolute;top:8px;right:8px}
footer{border-top:1px solid var(--grid);padding:20px 0 40px;color:var(--ink-2);font-size:14px}
#tooltip{position:fixed;z-index:5;pointer-events:none;background:var(--surface);color:var(--ink);font-size:13px;
padding:6px 10px;border-radius:6px;box-shadow:0 0 0 1px var(--ring),0 4px 12px rgba(0,0,0,.12);max-width:320px}
.line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.k1{stroke:var(--s1)}.k2{stroke:var(--s2)}.k3{stroke:var(--s3)}.k4{stroke:var(--s4)}.k5{stroke:var(--s5)}.k6{stroke:var(--s6)}
.legend{list-style:none;display:flex;flex-wrap:wrap;gap:4px 16px;padding:0;margin:0 0 6px;font-size:13px;color:var(--ink-2)}
.swatch{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:6px}
.swatch.k1{background:var(--s1)}.swatch.k2{background:var(--s2)}.swatch.k3{background:var(--s3)}.swatch.k4{background:var(--s4)}.swatch.k5{background:var(--s5)}.swatch.k6{background:var(--s6)}
.crosshair{stroke:var(--axis);stroke-width:1;visibility:hidden}
#tooltip{white-space:pre-line}
@media (max-width:560px){h1{font-size:26px}.charts{grid-template-columns:1fr}.policies{columns:1}}
"""

SCRIPT = """
(() => {
  document.documentElement.classList.add("js");
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = tabs.map((tab) => document.getElementById(tab.getAttribute("aria-controls")));
  function select(index, focus) {
    tabs.forEach((tab, i) => {
      const on = i === index;
      tab.setAttribute("aria-selected", on ? "true" : "false");
      tab.tabIndex = on ? 0 : -1;
      panels[i].hidden = !on;
    });
    if (focus) tabs[index].focus();
    history.replaceState(null, "", "#" + panels[index].id);
  }
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => select(i, false));
    tab.addEventListener("keydown", (event) => {
      const moves = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 };
      if (event.key in moves) {
        event.preventDefault();
        select((moves[event.key] + tabs.length) % tabs.length, true);
      }
    });
  });
  const start = panels.findIndex((panel) => "#" + panel.id === location.hash);
  select(start >= 0 ? start : 0, false);

  const tooltip = document.getElementById("tooltip");
  function place(x, y) {
    const box = tooltip.getBoundingClientRect();
    tooltip.style.left = Math.min(x + 12, window.innerWidth - box.width - 8) + "px";
    tooltip.style.top = Math.max(y - box.height - 12, 8) + "px";
  }
  function show(mark, x, y) {
    tooltip.textContent = mark.dataset.tip;
    tooltip.hidden = false;
    place(x, y);
  }
  document.addEventListener("pointerover", (event) => {
    const mark = event.target.closest("[data-tip]");
    if (mark) show(mark, event.clientX, event.clientY);
  });
  document.addEventListener("pointermove", (event) => {
    if (!tooltip.hidden && event.target.closest("[data-tip]")) place(event.clientX, event.clientY);
  });
  document.addEventListener("pointerout", (event) => {
    if (event.target.closest("[data-tip]")) tooltip.hidden = true;
  });
  document.addEventListener("focusin", (event) => {
    const mark = event.target.closest("[data-tip]");
    if (!mark) return;
    const box = mark.getBoundingClientRect();
    show(mark, box.left + box.width / 2, box.top);
  });
  document.addEventListener("focusout", () => { tooltip.hidden = true; });

  const report = JSON.parse(document.getElementById("report-data").textContent);
  const trainingRuns = (report.training_curves || { runs: [] }).runs;
  document.querySelectorAll("svg[data-curve]").forEach((svg) => {
    const field = svg.dataset.curve;
    const digits = Number(svg.dataset.digits);
    const [x0, x1, left, right] = ["x0", "x1", "left", "right"].map((key) => Number(svg.dataset[key]));
    const runs = trainingRuns.filter((run) => run.steps.some((step) => step[field] != null));
    const guide = svg.querySelector(".crosshair");
    svg.addEventListener("pointermove", (event) => {
      const box = svg.getBoundingClientRect();
      const px = ((event.clientX - box.left) * svg.viewBox.baseVal.width) / box.width;
      const at = Math.min(Math.max((px - left) / (right - left), 0), 1);
      const wanted = Math.round(x0 + at * (x1 - x0));
      const lines = runs.map((run) => {
        const near = run.steps.reduce((a, b) => (Math.abs(b.step - wanted) < Math.abs(a.step - wanted) ? b : a));
        const value = near[field] == null ? "\\u2014" : near[field].toFixed(digits);
        return run.label + ", step " + near.step + ": " + value;
      });
      tooltip.textContent = svg.getAttribute("aria-label") + "\\n" + lines.join("\\n");
      tooltip.hidden = false;
      place(event.clientX, event.clientY);
      const gx = left + ((wanted - x0) / (x1 - x0)) * (right - left);
      guide.setAttribute("x1", gx);
      guide.setAttribute("x2", gx);
      guide.style.visibility = "visible";
    });
    svg.addEventListener("pointerleave", () => {
      tooltip.hidden = true;
      guide.style.visibility = "hidden";
    });
  });

  document.querySelectorAll("button[data-copy]").forEach((button) => {
    button.addEventListener("click", () => {
      if (!navigator.clipboard) return;
      navigator.clipboard.writeText(button.dataset.copy).then(() => {
        button.textContent = "Copied";
        setTimeout(() => { button.textContent = "Copy"; }, 1500);
      });
    });
  });
  document.getElementById("download-data").addEventListener("click", () => {
    const text = document.getElementById("report-data").textContent;
    const url = URL.createObjectURL(new Blob([text], { type: "application/json" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "data.json";
    link.click();
    URL.revokeObjectURL(url);
  });
})();
"""


def render_html(data: dict[str, Any]) -> str:
    project = data["project"]
    checked = data["model_check"]
    verification = (
        f"Formal Verification (TLA+ & {checked['mutations_total']} Mutations)"
        if checked
        else "Formal Verification (TLA+ & Mutations)"
    )
    sections = [
        ("overview", "Overview & Problem", _overview_section(data)),
        ("results", "Results & Ablations", _results_section(data)),
        ("training", "Training Curves", _training_section(data)),
        ("verification", verification, _verification_section(data)),
        ("latency", "Voice Telephony Latency", _latency_section(data)),
        ("white-circle", "White Circle Calibration & SM120 Engineering", _white_circle_section(data)),
        ("reproducibility", "Reproducibility", _reproducibility_section(data)),
    ]
    tabs = "".join(
        f'<button type="button" role="tab" id="tab-{key}" aria-controls="{key}" aria-selected="false">{esc(label)}</button>'
        for key, label, _ in sections
    )
    panels = "".join(
        f'<section id="{key}" role="tabpanel" aria-labelledby="tab-{key}" tabindex="0">{body}</section>'
        for key, _, body in sections
    )
    embedded = json.dumps(data, ensure_ascii=False, sort_keys=True).replace("</", "<\\/")
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{esc(project['title'])}</title><style>{CSS}</style></head><body>"
        '<header class="wrap masthead">'
        f'<p class="kicker">{esc(project["track"])} · <code>{esc(project["model"])}</code></p>'
        f"<h1>{esc(project['title'])}</h1>"
        f'<p class="byline">Team lead: {esc(project["team_lead"])}</p></header>'
        f'<nav><div class="wrap" role="tablist" aria-label="Sections">{tabs}</div></nav>'
        f'<main class="wrap">{panels}</main>'
        '<footer class="wrap">'
        f"Team lead: {esc(project['team_lead'])} · every value on this page is read from data.json "
        '<button type="button" id="download-data" class="download needs-js">Download data.json</button></footer>'
        '<div id="tooltip" role="status" hidden></div>'
        f'<script type="application/json" id="report-data">{embedded}</script>'
        f"<script>{SCRIPT}</script></body></html>\n"
    )


# ---------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare-json", type=Path, required=True, help="compare_runs --out-json output")
    parser.add_argument("--conformance-json", type=Path, help="conformance --out-json output")
    parser.add_argument(
        "--latency-json", type=_run_argument, action="append", default=[], help="LABEL=latency.json, repeatable"
    )
    parser.add_argument("--training-curves-json", type=Path, help="extract_training_curves --out-json output")
    parser.add_argument("--error-analysis-json", type=Path, help="error_analysis --out-json output")
    parser.add_argument("--model-check", action="store_true", help="run the exhaustive model check in this process")
    parser.add_argument("--platform", type=Path, default=DEFAULT_PLATFORM, help="declared platform facts (JSON)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="outside the repository")
    args = parser.parse_args(argv)

    out_dir = args.out_dir.expanduser().resolve()
    if out_dir.is_relative_to(REPO_ROOT):
        print(f"--out-dir must be outside the repository ({REPO_ROOT})", file=sys.stderr)
        return 2
    labels = [label for label, _ in args.latency_json]
    if len(set(labels)) != len(labels):
        parser.error(f"each --latency-json label must be unique, got {labels}")
    inputs = [args.compare_json, args.conformance_json, args.training_curves_json, args.error_analysis_json]
    inputs.append(args.platform)
    for path in [*inputs, *(p for _, p in args.latency_json)]:
        if path is not None and not path.exists():
            raise SystemExit(f"missing input: {path}")

    results = load_results(args.compare_json)
    data = {
        "schema": 1,
        **project_facts(json.loads(args.platform.read_text(encoding="utf-8"))),
        "results": results,
        "conformance": load_conformance(args.conformance_json) if args.conformance_json else None,
        "latency": [load_latency(label, path) for label, path in args.latency_json],
        "model_check": run_model_check() if args.model_check else None,
        "training_curves": load_training_curves(args.training_curves_json) if args.training_curves_json else None,
        "error_analysis": (
            load_error_analysis(args.error_analysis_json, results) if args.error_analysis_json else None
        ),
    }
    for track in undisclosed_partner_tracks(data["project"]["partner_tracks"], data["platforms"]):
        print(f"warning: partner track {track!r} has no row in Platforms used: it would not count", file=sys.stderr)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "data.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "index.html").write_text(render_html(data), encoding="utf-8")
    print(f"writeup: {out_dir / 'index.html'} (data: {out_dir / 'data.json'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
