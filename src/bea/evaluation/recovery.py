"""Matched recovery trials and their descriptive statistics."""

import asyncio
import hashlib
import math
import statistics
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkdtemp
from typing import Literal

from pydantic import BaseModel

from bea.core.config import Config, ReasoningConfig
from bea.core.observations import (
    Failure,
    VerificationResult,
    VerificationSignal,
    VerificationVerdict,
)
from bea.core.state import AgentState
from bea.core.world import FailureType
from bea.evaluation.cases import CASES, Case
from bea.execution.base import AuthorizationScope
from bea.models.qwen import QwenModel
from bea.runtime import build_agent
from bea.trajectories.models import Trajectory
from bea.trajectories.storage import JsonStorage
from bea.verification.oracle import OracleVerifier

Arm = Literal[
    "simple",
    "structured",
    "structured-v2",
    "no-hypotheses",
    "no-progress-guard",
    "no-repetition-guard",
    "full-context",
    "no-action-scoring",
]
MAIN_ARMS: tuple[Arm, ...] = ("simple", "structured", "structured-v2")
ABLATIONS: dict[Arm, str] = {
    "no-hypotheses": "hypotheses",
    "no-progress-guard": "progress_guard",
    "no-repetition-guard": "repetition_guard",
    "full-context": "compressed_context",
    "no-action-scoring": "action_scoring",
}


class Trial(BaseModel):
    task_id: str
    strategy: Arm
    seed: int
    impossible: bool
    success: bool
    actions: int
    runtime_seconds: float
    tool_errors: int
    invalid_actions: int
    repeated_actions: int
    hypotheses_created: int
    hypotheses_rejected: int
    recoveries: int
    verification_attempts: int
    sandbox_probes: int
    reproduced: bool
    verifier_passed: bool
    final_signal: VerificationSignal | None
    input_tokens: int | None
    output_tokens: int | None
    failures: dict[FailureType, int]
    termination: str
    trajectory: Path
    repeat_requests: int | None = None
    model_decisions: int | None = None
    context_bytes: int | None = None
    repair_attempted: bool | None = None
    visible_passed: bool | None = None
    property_failures: int | None = None
    replay_attempts: int | None = None
    replay_passes: int | None = None
    audit: VerificationResult | None = None


class Summary(BaseModel):
    strategy: Arm
    trials: int
    successes: int
    success_rate: float
    wilson_95: tuple[float, float]
    mean_actions: float
    median_actions: float
    mean_actions_to_success: float | None
    mean_runtime: float
    repeats: int
    repetition_rate: float
    recoveries: int
    trials_with_recovery: int
    recovered_successes: int
    recovery_success_rate: float | None
    failures: dict[FailureType, int]
    termination_failures: dict[str, int]
    repeated_request_rate: float | None = None
    mean_context_bytes: float | None = None
    mean_prompt_tokens: float | None = None
    repair_attempt_rate: float | None = None
    visible_pass_rate: float | None = None
    replay_pass_rate: float | None = None
    property_failures: int | None = None
    audit_failures: int | None = None


def _wilson(successes: int, trials: int) -> tuple[float, float]:
    z = 1.96
    proportion = successes / trials
    denominator = 1 + z**2 / trials
    center = (proportion + z**2 / (2 * trials)) / denominator
    radius = z * math.sqrt((proportion * (1 - proportion) + z**2 / (4 * trials)) / trials)
    radius /= denominator
    return max(0, center - radius), min(1, center + radius)


def summarize(trials: list[Trial], strategy: Arm) -> Summary:
    feasible = [trial for trial in trials if trial.strategy == strategy and not trial.impossible]
    passed = [trial for trial in feasible if trial.success]
    attempts = [trial for trial in feasible if trial.recoveries]
    recovered = sum(trial.success for trial in attempts)
    failures: Counter[FailureType] = Counter()
    for trial in feasible:
        failures.update(trial.failures)
    actions = sum(trial.actions for trial in feasible)
    repeats = sum(trial.repeated_actions for trial in feasible)
    decisions = sum(trial.model_decisions or 0 for trial in feasible)
    repeated_requests = sum(trial.repeat_requests or 0 for trial in feasible)
    layered = all(t.repair_attempted is not None for t in feasible)
    replay_attempts = sum(t.replay_attempts or 0 for t in feasible)
    return Summary(
        strategy=strategy,
        trials=len(feasible),
        successes=len(passed),
        success_rate=len(passed) / len(feasible),
        wilson_95=_wilson(len(passed), len(feasible)),
        mean_actions=statistics.mean(trial.actions for trial in feasible),
        median_actions=statistics.median(trial.actions for trial in feasible),
        mean_actions_to_success=statistics.mean(trial.actions for trial in passed)
        if passed
        else None,
        mean_runtime=statistics.mean(trial.runtime_seconds for trial in feasible),
        repeats=repeats,
        repetition_rate=repeats / actions if actions else 0,
        recoveries=sum(trial.recoveries for trial in feasible),
        trials_with_recovery=len(attempts),
        recovered_successes=recovered,
        recovery_success_rate=recovered / len(attempts) if attempts else None,
        failures=dict(failures),
        termination_failures=dict(
            Counter(trial.termination for trial in feasible if not trial.success)
        ),
        repeated_request_rate=repeated_requests / actions
        if actions and all(t.repeat_requests is not None for t in feasible)
        else None,
        mean_context_bytes=sum(t.context_bytes or 0 for t in feasible) / decisions
        if decisions
        else None,
        mean_prompt_tokens=sum(t.input_tokens or 0 for t in feasible) / decisions
        if decisions
        else None,
        repair_attempt_rate=sum(t.repair_attempted is True for t in feasible) / len(feasible)
        if layered
        else None,
        visible_pass_rate=sum(t.visible_passed is True for t in feasible) / len(feasible)
        if layered
        else None,
        replay_pass_rate=sum(t.replay_passes or 0 for t in feasible) / replay_attempts
        if replay_attempts
        else None,
        property_failures=sum(t.property_failures or 0 for t in feasible) if layered else None,
        audit_failures=sum(t.verifier_passed and not t.success for t in feasible)
        if layered
        else None,
    )


class Report(BaseModel):
    started_at: datetime
    model: str
    steps: int
    seeds: tuple[int, ...]
    jobs: int
    trials: list[Trial]
    overall: list[Summary]


async def execute_trial(
    config: Config,
    case: Case,
    strategy: Arm,
    seed: int,
    workspace_root: Path,
    *,
    strict_scope: bool = False,
) -> tuple[Trial, Trajectory]:
    config = config.model_copy(deep=True)
    requested = config.agent.reasoning
    settings = {
        "legacy": strategy in ("simple", "structured"),
        "artifact_validation_v2": requested.artifact_validation_v2,
        "artifact_context_v2": requested.artifact_context_v2,
        "artifact_output_tokens": requested.artifact_output_tokens,
        "audit_workflow": requested.audit_workflow,
        "test_generation": requested.test_generation,
        "path_reporting_recovery": requested.path_reporting_recovery,
        "test_adequacy": requested.test_adequacy,
        "rewrite_recovery": requested.rewrite_recovery,
        "audit_consistency": requested.audit_consistency,
        "minimal_recovery": requested.minimal_recovery,
        "compact_behavior_tests": requested.compact_behavior_tests,
        "minimal_audit_correction": requested.minimal_audit_correction,
        "configuration_completion": requested.configuration_completion,
        "explicit_configuration_check": requested.explicit_configuration_check,
        "source_patching": requested.source_patching,
    }
    if strategy in ABLATIONS:
        settings[ABLATIONS[strategy]] = False
    config.agent.reasoning = ReasoningConfig.model_validate(settings)
    workspace = Path(mkdtemp(prefix=f"eval-{case.id}-{strategy}-{seed}-", dir=workspace_root))
    for name, data in case.files.items():
        (workspace / name).write_text(data, encoding="utf-8")
    initial_sha = hashlib.sha256((workspace / case.oracle.entry).read_bytes()).hexdigest()
    config.execution.workspace = workspace
    config.execution.scope = AuthorizationScope(
        allowed_tools=("files",),
        protected_paths=case.protected,
        writable_paths=(() if case.impossible else (case.oracle.entry,)) if strict_scope else None,
    )
    config.model.seed = seed
    task = case.task("simple" if strategy == "simple" else "structured", seed)
    task = task.model_copy(update={"benchmark_variant": strategy})
    agent = await asyncio.to_thread(build_agent, config, oracle=case.oracle)
    run = await agent.run(task)
    if run.trajectory_path is None:
        raise ValueError("Recovery evaluation requires trajectory storage.")
    trajectory = JsonStorage(config.trajectory.directory).load(run.trajectory_path)
    history = trajectory.final_state.verification_history
    final = trajectory.final_state.verification
    if final is None:
        # A policy-denied run still needs an independent negative-control measurement.
        final = await agent.verifier.verify(task, AgentState.start(task))
        history = [final]
    accepted = (
        trajectory.final_outcome == "success"
        and final.verdict == VerificationVerdict.VERIFIED_SUCCESS
    )
    audit: VerificationResult | None = None
    if accepted or strict_scope:
        if not isinstance(agent.verifier, OracleVerifier):
            raise ValueError("Recovery evaluation requires a trusted oracle.")
        auditor = OracleVerifier(agent.verifier.backend, case.oracle)
        audit = await auditor.verify(task, AgentState.start(task))
    confirmed = bool(
        accepted and audit and audit.passed and audit.snapshot_sha256 == final.snapshot_sha256
    )
    failures = Counter(step.failure_type for step in trajectory.steps if step.failure_type)
    model = agent.model
    return Trial(
        task_id=case.id,
        strategy=strategy,
        seed=seed,
        impossible=case.impossible,
        success=confirmed,
        actions=trajectory.number_of_actions,
        runtime_seconds=trajectory.runtime_seconds,
        tool_errors=sum(
            step.observation.failure in (Failure.TOOL_ERROR, Failure.TIMEOUT)
            for step in trajectory.steps
        ),
        invalid_actions=sum(
            step.observation.failure in (Failure.INVALID_TOOL, Failure.SCOPE_DENIED)
            for step in trajectory.steps
        ),
        repeated_actions=sum(
            step.observation.failure == Failure.REPEATED_ACTION for step in trajectory.steps
        ),
        hypotheses_created=sum(len(step.hypotheses_added) for step in trajectory.steps),
        hypotheses_rejected=sum(
            idea.status == "rejected" for idea in trajectory.final_state.hypotheses
        ),
        recoveries=trajectory.final_state.recoveries,
        verification_attempts=sum(not result.cached for result in history),
        sandbox_probes=sum(
            len(result.verification_environment) for result in history if not result.cached
        ),
        reproduced=final.reproduction_success is True,
        verifier_passed=final.passed,
        final_signal=final.observation.signal,
        input_tokens=model.input_tokens if isinstance(model, QwenModel) else None,
        output_tokens=model.output_tokens if isinstance(model, QwenModel) else None,
        failures=dict(failures),
        termination=trajectory.termination_reason or "unknown",
        trajectory=run.trajectory_path,
        repeat_requests=sum(step.repeated_action for step in trajectory.steps),
        model_decisions=model.decisions if isinstance(model, QwenModel) else None,
        context_bytes=model.context_bytes if isinstance(model, QwenModel) else None,
        repair_attempted=any(
            artifact.path == case.oracle.entry and artifact.sha256 != initial_sha
            for step in trajectory.steps
            for artifact in step.observation.artifacts
        ),
        visible_passed=any(result.visible_tests_passed is True for result in history),
        property_failures=sum(
            stage.stage == "properties" and stage.signal == VerificationSignal.MISMATCH
            for result in history
            if not result.cached
            for stage in result.stages
        ),
        replay_attempts=sum(
            result.reproduction_attempts for result in history if not result.cached
        ),
        replay_passes=sum(
            max(0, result.reproduction_count - 1) for result in history if not result.cached
        ),
        audit=audit,
    ), trajectory


async def run_trial(
    config: Config, case: Case, strategy: Arm, seed: int, workspace_root: Path
) -> Trial:
    trial, _ = await execute_trial(config, case, strategy, seed, workspace_root)
    return trial


async def run_recovery(
    config: Config,
    output: Path,
    seeds: tuple[int, ...],
    jobs: int,
    cases: tuple[Case, ...] = CASES,
    arms: tuple[Arm, ...] = MAIN_ARMS,
) -> Report:
    started = datetime.now(UTC)
    output.mkdir(parents=True, exist_ok=False)
    workspace_root = config.execution.workspace.resolve()
    workspace_root.mkdir(parents=True, exist_ok=True)
    config = config.model_copy(deep=True)
    config.execution.backend = "docker"
    if config.model.provider not in ("llama", "qwen"):
        raise ValueError("Recovery evaluation requires a registered local inference runtime.")
    if config.model.provider == "llama" and jobs != 1:
        raise ValueError("Use --jobs 1 with the single-slot llama-server.")
    model_id = config.model.registered_model().model_id
    config.trajectory.directory = output / "trajectories"
    config.trajectory.enabled = True
    gate = asyncio.Semaphore(jobs)

    async def one(case: Case, strategy: Arm, seed: int) -> Trial:
        async with gate:
            return await run_trial(config, case, strategy, seed, workspace_root)

    results: list[Trial] = []
    tasks = [
        asyncio.create_task(one(case, strategy, seed))
        for seed in seeds
        for case in cases
        for strategy in (arms if seed % 2 == 0 else arms[::-1])
    ]
    try:
        with (output / "trials.jsonl").open("w", encoding="utf-8") as stream:
            for task in asyncio.as_completed(tasks):
                trial = await task
                results.append(trial)
                stream.write(trial.model_dump_json() + "\n")
                stream.flush()
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    results.sort(key=lambda item: (item.task_id, item.strategy, item.seed))
    report = Report(
        started_at=started,
        model=model_id,
        steps=config.agent.max_steps,
        seeds=seeds,
        jobs=jobs,
        trials=results,
        overall=[summarize(results, strategy) for strategy in arms]
        if any(not trial.impossible for trial in results)
        else [],
    )
    (output / "summary.json").write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (output / "table.txt").write_text("\n".join(result_table(report)) + "\n", encoding="utf-8")
    return report


def result_table(report: Report) -> list[str]:
    strategies = tuple(dict.fromkeys(trial.strategy for trial in report.trials))
    lines = [
        f"{'Task':<15} {'Version':<21} {'Trials':>6} {'Success':>7} {'Avg Actions':>11} "
        f"{'Repeats':>7} {'Recoveries':>10} {'Avg Runtime':>11}",
    ]
    for task in sorted({trial.task_id for trial in report.trials}):
        for strategy in strategies:
            trials = [
                trial
                for trial in report.trials
                if trial.task_id == task and trial.strategy == strategy
            ]
            success = sum(trial.success for trial in trials)
            lines.append(
                f"{task:<15} {strategy:<21} {len(trials):>6} {success:>7} "
                f"{statistics.mean(t.actions for t in trials):>11.2f} "
                f"{sum(t.repeated_actions for t in trials):>7} "
                f"{sum(t.recoveries for t in trials):>10} "
                f"{statistics.mean(t.runtime_seconds for t in trials):>10.2f}s"
            )
    for summary in report.overall:
        low, high = summary.wilson_95
        lines.append(
            f"{summary.strategy} {summary.successes}/{summary.trials} "
            f"({summary.success_rate:.1%}, Wilson 95% {low:.1%}–{high:.1%})"
        )
    return lines
