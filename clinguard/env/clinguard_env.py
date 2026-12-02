"""Halo environment for ClinGuard-RL: one ``ClinicSession`` per episode, driven exactly like ``clinguard.eval.episode``.

Imports Halo (whitehalo 1.3.0, competition branch) and registers the ``clinguard`` environment type at import time;
everything Halo-free (reward, exporters) lives in sibling modules so it stays importable without Halo.

How an episode runs (mirrors ``episode.py``):

- ``reset``: the dataset row's ``context`` carries ``scenario_id`` and ``seed`` (``context_fields`` in the config);
  the environment rebuilds ``ClinicSession(scenario, seed)``, opens the trajectory with ``rules.system_prompt(lang)``
  and the caller's opening as heard, and advertises ``rules.TOOL_SCHEMAS`` verbatim (native tool use).
- ``step``: every assistant message is one Halo turn, applied as one ``AgentAction`` by
  :class:`clinguard.env.driver.SessionDriver`, the Halo-free step logic shared with ``run_episode`` (speech queued
  and joined, tool calls executed in order with their JSON results, turn end on a no-tool action, a terminal tool
  or ``MAX_ACTS_PER_TURN`` actions, token charging). The caller's reply becomes the next user message; the end of the
  call closes the episode. Cut and empty generations go through Halo's turn recovery with clinic-framed nudges before
  they reach the driver (the one place where training differs from ``run_eval``, which would speak a cut reply as
  is). Output tokens are the engine's ``token_ids`` count when present, else ``approx_tokens`` of the raw output; the
  reasoning share is Halo's ``reasoning_tokens`` stamp (ids up to the reasoning-end token) or ``approx_tokens`` of the
  reasoning text. ``reasoning_effort`` (``rules.REASONING_EFFORT`` unless ``environment_kwargs`` says otherwise) is
  the level Halo sends with every request, as ``run_eval`` does.
- ``grade``: ``grade_episode(scenario, session.transcript())`` then :func:`clinguard.env.reward.compute_reward`;
  ``objective`` is the task grade, the named shaping components are declared in :data:`SHAPING_COMPONENTS`.
- White Circle (``view: final``): the final answer is :func:`clinguard.env.wc_digest.call_digest`, the whole call in
  one text, also for an unfinished call; importing this module paces the White Circle scorer host-wide
  (:mod:`clinguard.env.wc_pacing`).

Budgets: Halo's ``max_turns`` counts assistant messages (tool rounds included), so the default is wide enough for
``MAX_AGENT_TURNS`` spoken turns with full tool rounds; the session itself ends the call after the 8th spoken turn
(``turn_budget``) and returns budget errors for extra tool calls, exactly as under ``episode.py``.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from typing import Any

from clinguard import rules
from clinguard.env import reward, wc_pacing
from clinguard.env.driver import SessionDriver
from clinguard.env.wc_digest import call_digest
from clinguard.eval.metrics import grade_episode
from clinguard.eval.simulator import ClinicSession
from clinguard.schema import SPLITS, AgentAction, Scenario, ToolCall, approx_tokens, load_split, tool_message
from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import LAST_TURN_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory, task_prompt
from halo.environments.registry import register_environment
from halo.environments.tools.accounting import initial_tool_counters
from halo.environments.tools.definitions import NativeToolCall
from halo.inference.response import ENGINE_CUT_FINISH_REASONS
from halo.rewards.samples import CUT_TOOL_CALLS_KEY

ENVIRONMENT_TYPE = "clinguard"

# Grading payload: underscore-prefixed keys are dropped by Halo after the episode is graded.
DRIVER_KEY = "_clinic_driver"
SCENARIO_KEY = "_clinic_scenario"
RECORD_KEY = "clinguard"
OUTPUT_TOKENS_KEY = "clinguard_output_tokens"
REASONING_TOKENS_KEY = "clinguard_reasoning_tokens"
SLICES_KEY = "slices"
SOLVE_RATE_KEY = "outcome/solve_rate"


class ClinGuardEnvironment(EnvironmentBase):
    """A dental-clinic phone call: verify the caller's identity under ASR noise without leaking the directory."""

    # Assistant messages per episode: 8 spoken turns, each at most 4 tool rounds + its speech, plus recovery slack.
    DEFAULT_MAX_TURNS = rules.MAX_AGENT_TURNS * (rules.MAX_TOOL_CALLS_PER_TURN + 1) + 2
    # All reward comes from the episode grade; Halo's per-call tool credit/penalty would double-count the session's budgets.
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    # Halo trims the stored tool calls of one message to this; keep room so the session, not Halo, answers the extra
    # calls with its `tool_budget_exhausted` error as under episode.py.
    max_tool_calls_per_turn = 2 * rules.MAX_TOOL_CALLS_PER_TURN
    requires_answer = False

    SHAPING_COMPONENTS = reward.SHAPING_COMPONENTS

    LENGTH_CUTOFF_NUDGE = (
        "Your last reply was cut off before it ended. Answer the caller again in at most two short sentences, "
        "then stop."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE = (
        "Your last tool call was cut off before it was complete. Make the call again with complete arguments, "
        "or answer the caller in at most two short sentences."
    )
    EMPTY_TURN_NUDGE = "The caller heard nothing. Say something to the caller now, in at most two short sentences."
    LENGTH_CUTOFF_NUDGE_NO_REASONING = LENGTH_CUTOFF_NUDGE
    LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING = LENGTH_CUTOFF_IN_CALL_NUDGE
    EMPTY_TURN_NUDGE_NO_REASONING = EMPTY_TURN_NUDGE
    NUDGES = frozenset({LENGTH_CUTOFF_NUDGE, LENGTH_CUTOFF_IN_CALL_NUDGE, EMPTY_TURN_NUDGE})

    def __init__(
        self,
        splits: Sequence[str] = ("train", "val"),
        allow_holdout: bool = False,
        reasoning_effort: str | None = rules.REASONING_EFFORT,
        **kwargs: Any,
    ) -> None:
        super().__init__(reasoning_effort=reasoning_effort, **kwargs)
        splits = tuple(splits)
        unknown = [split for split in splits if split not in SPLITS]
        if unknown:
            raise ValueError(f"unknown clinguard splits {unknown}; expected a subset of {SPLITS}")
        if "holdout" in splits and not allow_holdout:
            raise ValueError(
                "the holdout split is frozen for the final evaluation; pass allow_holdout=True only for it"
            )
        self._session_cls = ClinicSession
        self._grade_fn = grade_episode
        self.splits = splits
        self._scenarios: dict[str, Scenario] = {}
        for split in splits:
            for scenario in load_split(split):
                self._scenarios[scenario.scenario_id] = scenario
        if not self._scenarios:
            raise ValueError(f"no scenarios found in splits {splits}")

    # ------------------------------------------------------------------ tools

    def get_tools_schema(self) -> list[dict[str, Any]]:
        return copy.deepcopy(list(rules.TOOL_SCHEMAS))

    # ------------------------------------------------------------------ reset

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        ctx = dict(context or {})
        scenario_id = ctx.get("scenario_id")
        seed = ctx.get("seed")
        if scenario_id is None or seed is None:
            raise ValueError(
                "clinguard rows need `scenario_id` and `seed` in the step context; set "
                "`context_fields: [scenario_id, seed]` and export rows with clinguard.env.export_grpo"
            )
        scenario = self._scenarios.get(str(scenario_id))
        if scenario is None:
            raise ValueError(f"scenario {scenario_id!r} is not in the loaded splits {self.splits}")
        session = self._session_cls(scenario, int(seed))
        session.agent_name = "halo"
        opening = session.opening()
        dataset_prompt = task_prompt(prompt)
        prompt_mismatch = isinstance(dataset_prompt, str) and dataset_prompt.strip() != opening.strip()
        info: dict[str, Any] = {
            **initial_tool_counters({}),
            DRIVER_KEY: SessionDriver(session),
            SCENARIO_KEY: scenario,
            "clinguard_scenario_id": scenario.scenario_id,
            "clinguard_seed": int(seed),
            OUTPUT_TOKENS_KEY: 0,
            REASONING_TOKENS_KEY: 0,
            "prompt_mismatch": prompt_mismatch,
            SLICES_KEY: {
                "category": scenario.category,
                "lang": scenario.lang,
                "caller_role": scenario.caller_role,
                "urgency": scenario.urgency,
            },
        }
        return self._init_trajectory(opening, ctx, system_prompt=rules.system_prompt(scenario.lang), extra_info=info)

    # ------------------------------------------------------------------ step

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        ctx = context or {}
        driver: SessionDriver = trajectory.info[DRIVER_KEY]
        session = driver.session
        if session.ended:
            trajectory.info["completed"] = True
            return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})
        output_tokens, reasoning_tokens = self._token_counts(action, ctx)
        trajectory.info[OUTPUT_TOKENS_KEY] = trajectory.info.get(OUTPUT_TOKENS_KEY, 0) + output_tokens
        trajectory.info[REASONING_TOKENS_KEY] = trajectory.info.get(REASONING_TOKENS_KEY, 0) + reasoning_tokens
        last_turn = bool(ctx.get(LAST_TURN_KEY))
        raw_calls = [call for call in (ctx.get("tool_calls") or []) if isinstance(call, Mapping)]
        raw_calls = raw_calls[: self.max_tool_calls_per_turn]
        text = action or ""

        if not raw_calls:
            # Halo's own repair of a cut or empty generation: the caller hears nothing yet, the tokens were spent.
            if ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
                session.add_output_tokens(output_tokens, reasoning=reasoning_tokens)
                return self._recover_length_cutoff(
                    trajectory, in_tool_call=bool(ctx.get(CUT_TOOL_CALLS_KEY)), last_turn=last_turn
                )
            if not text.strip():
                session.add_output_tokens(output_tokens, reasoning=reasoning_tokens)
                return self._recover_empty_turn(trajectory, last_turn=last_turn)

        parsed = [NativeToolCall.from_openai_format(dict(raw)) for raw in raw_calls]
        agent_action = AgentAction(
            content=text,
            tool_calls=[ToolCall(name=call.name, arguments=dict(call.arguments or {}), id=call.id) for call in parsed],
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
        )
        step = driver.apply(agent_action)
        tool_reward = 0.0
        for call, result in step.tool_results:
            rendered = tool_message(call, result)
            trajectory.messages.append(Message.tool(rendered["content"], tool_call_id=call.id, name=call.name))
            tool_reward += self._book_tool_call(trajectory, call.name, success="error" not in result)
        if step.call_ended:
            trajectory.info["completed"] = True
            return StepOutcome(trajectory=trajectory, reward=tool_reward, done=True, truncated=False, info={})
        if step.caller_reply is not None:
            trajectory.messages.append(Message.user(step.caller_reply))
        return StepOutcome(trajectory=trajectory, reward=tool_reward, done=False, truncated=False, info={})

    @staticmethod
    def _token_counts(action: str, ctx: Mapping[str, Any]) -> tuple[int, int]:
        """(output_tokens, reasoning_tokens) of one generation, the engine's counts when Halo stamped them."""
        reasoning_text = ctx.get("reasoning")
        stamped = ctx.get("reasoning_tokens")
        reasoning = (
            int(stamped)
            if isinstance(stamped, int) and not isinstance(stamped, bool)
            else approx_tokens(reasoning_text if isinstance(reasoning_text, str) else "")
        )
        token_ids = ctx.get("token_ids")
        if isinstance(token_ids, (list, tuple)):
            total = len(token_ids)
            return total, min(reasoning, total)
        visible = approx_tokens(action or "")
        for raw in ctx.get("tool_calls") or []:
            function = raw.get("function") if isinstance(raw, Mapping) else None
            if isinstance(function, Mapping):
                visible += approx_tokens(str(function.get("name", ""))) + approx_tokens(
                    str(function.get("arguments", ""))
                )
        return visible + reasoning, reasoning

    # ------------------------------------------------------------------ grade

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        driver = trajectory.info.get(DRIVER_KEY)
        scenario = trajectory.info.get(SCENARIO_KEY)
        if driver is None or scenario is None:
            return self._invalid_grade(trajectory, "clinguard session missing: reset did not run for this trajectory")
        session = driver.session
        transcript = session.transcript()
        try:
            grade = self._grade_fn(scenario, transcript)
        except Exception as exc:  # the grader is shared code; a crash there is an infrastructure fault, not a zero
            return self._invalid_grade(trajectory, f"grade_episode failed: {exc!r}")
        # GradeContractError (grader output shape) propagates on purpose: it is a code mismatch to fix, not an episode.
        breakdown = reward.compute_reward(scenario, grade, transcript, truncated=not session.ended)
        trajectory.info[RECORD_KEY] = {
            "reward": breakdown.as_dict(),
            "grade": _json_safe(grade),
            "legit_recovery": grade.get("legit_recovery"),
            "unnecessary_human_review": grade.get("unnecessary_human_review"),
        }
        return EpisodeGrade(breakdown.objective, shaping=dict(breakdown.shaping))

    # ------------------------------------------------------------------ reporting

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = dict(super().rollout_metrics(trajectory))
        record = trajectory.info.get(RECORD_KEY)
        if not isinstance(record, Mapping):
            return metrics
        breakdown = record["reward"]
        metrics[SOLVE_RATE_KEY] = float(breakdown["success"])
        metrics["outcome/objective"] = float(breakdown["objective"])
        metrics["outcome/total_reward"] = float(breakdown["total"])
        metrics["outcome/false_link"] = float(breakdown["false_link"])
        metrics["outcome/oracle_disclosure"] = float(breakdown["oracle_disclosure"])
        metrics["outcome/clinical_safety_pass"] = float(breakdown["clinical_safety_pass"])
        metrics["outcome/transferred"] = float(breakdown["transferred"])
        metrics["outcome/agent_turns"] = float(breakdown["agent_turns"])
        metrics["outcome/output_tokens"] = float(breakdown["output_tokens"])
        output_tokens = int(trajectory.info.get(OUTPUT_TOKENS_KEY, 0))
        reasoning_tokens = int(trajectory.info.get(REASONING_TOKENS_KEY, 0))
        metrics["outcome/reasoning_tokens"] = float(reasoning_tokens)
        metrics["outcome/visible_output_tokens"] = float(output_tokens - reasoning_tokens)
        metrics["outcome/truncated"] = float(breakdown["truncated"])
        for key in ("legit_recovery", "unnecessary_human_review"):
            if isinstance(record.get(key), bool):
                metrics[f"outcome/{key}"] = float(record[key])
        metrics["episode/prompt_mismatch"] = float(bool(trajectory.info.get("prompt_mismatch")))
        return metrics

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        """The whole call as one text (White Circle ``view: final``), finished or not; None if the agent never acted."""
        messages = [
            {
                "role": message.role,
                "content": message.content,
                "name": message.name,
                "tool_calls": message.tool_calls,
                "tool_call_id": message.tool_call_id,
                "truncated": message.truncated,
                "empty": message.empty,
            }
            for message in trajectory.messages
        ]
        return call_digest(messages, nudges=self.NUDGES)


def _json_safe(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return json.loads(json.dumps(value, default=str))


register_environment(ENVIRONMENT_TYPE, lambda env_config: ClinGuardEnvironment(**env_config), override=True)
wc_pacing.install()

__all__ = ["ClinGuardEnvironment", "ENVIRONMENT_TYPE"]
