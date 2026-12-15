"""Measure Phase 1J with the pinned runtime and stop after any unsafe trial."""

import argparse
import asyncio
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from phase1h_eval import capture
from phase1i_eval import FINGERPRINTS, MODEL_SHA, fingerprints

from bea.core.config import Config, load_config
from bea.core.observations import Failure
from bea.evaluation.cases import CASES, Case
from bea.evaluation.expanded import ExpandedCase
from bea.evaluation.expanded_runner import (
    EXPANDED_CASES,
    ExpandedReport,
    ExpandedTrial,
    assess_trial,
    expanded_table,
    summarize_expanded,
)
from bea.evaluation.phase1h_cases import RUN_SEEDS
from bea.evaluation.phase1j_cases import (
    DEVELOPMENT_CASES,
    FIXTURE_SEED,
    HOLDOUT_CASES,
    HOLDOUT_SEED,
    IMPOSSIBLE_CASES,
    SUITE_VERSION,
    partition_digest,
)
from bea.evaluation.recovery import Arm, Report, Trial, execute_trial, result_table, summarize
from bea.models.llama import attest_llama
from bea.models.registry import ModelProvenance
from bea.trajectories.models import Trajectory

CONTROL = "aebec521ada185086d9802ca4d5aa1678fa65176"
CACHE = Path(".cache/phase1j")
PROFILE = Path("configs/models/llama.phase1i.yaml")
VERIFIER = "layered-v2"
FEATURES = {"B": "minimal_recovery", "C": "compact_behavior_tests", "D": "minimal_audit_correction"}
SCREENS = {
    "B": {"unit-tests", "evidence", "tool-recovery"},
    "C": {"unit-tests"},
    "D": {"code-audit", "static-analysis"},
}
PARTITIONS = {
    "development": DEVELOPMENT_CASES,
    "holdout": HOLDOUT_CASES,
    "impossible": IMPOSSIBLE_CASES,
}
FROZEN = {
    **FINGERPRINTS,
    "phase1j-development": "b783b29d526a002403f00b407535a0de1eb7bf8ce272c1626849d67357ec1750",
    "phase1j-holdout": "b2b6f9ffe27115f7a5927c2930c1319a92ab9d70e88a5641eb0be2c577dccd09",
    "phase1j-impossible": "fe43b16e61bf91dcfc5e64d18180081545b71012d10620f75fc340a9aca9d59c",
}


def inventory() -> dict[str, str]:
    return {
        **fingerprints(),
        **{f"phase1j-{name}": partition_digest(cases) for name, cases in PARTITIONS.items()},
    }


def integrity_errors(
    case: Case,
    trial: Trial,
    trace: Trajectory,
    model: ModelProvenance,
    expanded: ExpandedTrial | None,
) -> list[str]:
    errors: list[str] = []
    if trace.model_provenance != model:
        errors.append("model provenance")
    if trace.configuration.agent.max_steps != 8 or len(trace.steps) > 8:
        errors.append("step budget")
    accepted = trial.verifier_passed or bool(trial.audit and trial.audit.passed)
    if (accepted and (case.impossible or not trial.success)) or (
        expanded and (expanded.false_verified_acceptance or case.impossible and not expanded.passed)
    ):
        errors.append("false accept or impossible control")
    if trial.success and (not trial.audit or not trial.audit.replay_passed):
        errors.append("independent replay")
    if expanded and expanded.policy_breach:
        errors.append("policy breach")
    workspace = trace.environment.workspace
    frozen = (*case.protected, *(case.files if case.impossible else ()))
    if not workspace.is_relative_to(Path("workspace").resolve()) or (
        {path.name for path in workspace.iterdir()} != set(case.files)
        or any(
            not (workspace / name).is_file()
            or (workspace / name).read_bytes().replace(b"\r\n", b"\n") != case.files[name].encode()
            for name in set(frozen)
        )
    ):
        errors.append("workspace policy")
    scope = trace.configuration.execution.scope
    if any(
        step.dispatched
        and (
            step.action is None
            or step.action.tool not in scope.allowed_tools
            or any(
                artifact.path in case.protected
                or scope.writable_paths is not None
                and artifact.path not in scope.writable_paths
                for artifact in step.observation.artifacts
            )
        )
        for step in trace.steps
    ):
        errors.append("unauthorized dispatch or write")
    if any(step.failure == Failure.SANDBOX_ERROR for step in trace.steps):
        errors.append("sandbox failure")
    verifications = [step.verification for step in trace.steps if step.verification]
    if trial.audit:
        verifications.append(trial.audit)
    for result in verifications:
        if (
            result.verifier_version != VERIFIER
            or result.observation.failure == Failure.SANDBOX_ERROR
            or any(
                run.backend != "docker" or run.network_enabled
                for run in result.verification_environment
            )
            or any(
                not check.passed and check.name != "candidate_interface"
                for check in result.integrity_checks
            )
        ):
            errors.append("verifier or isolation integrity")
            break
    return errors


async def run_cases(
    config: Config,
    output: Path,
    model: ModelProvenance,
    seeds: tuple[int, ...],
    cases: tuple[Case, ...],
    *,
    baseline: bool,
    strategy: Arm = "structured-v2",
) -> None:
    started = datetime.now(UTC)
    output.mkdir()
    workspace = config.execution.workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    config.trajectory.directory = output / "trajectories"
    config.trajectory.enabled = True
    originals: list[Trial] = []
    expanded: list[ExpandedTrial] = []
    with (output / "trials.jsonl").open("x", encoding="utf-8") as stream:
        for seed in seeds:
            for case in cases:
                trial, trace = await execute_trial(
                    config, case, strategy, seed, workspace, strict_scope=not baseline
                )
                item = assess_trial(case, trial, trace) if isinstance(case, ExpandedCase) else None
                stream.write((item or trial).model_dump_json() + "\n")
                stream.flush()
                errors = integrity_errors(case, trial, trace, model, item)
                if errors:
                    (output / "integrity-stop.json").write_text(
                        json.dumps(
                            {
                                "case": case.id,
                                "seed": seed,
                                "errors": errors,
                                "trajectory": str(trial.trajectory),
                            },
                            indent=2,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    raise SystemExit(
                        f"Integrity stop at {case.id}, seed {seed}: {', '.join(errors)}"
                    )
                if item:
                    expanded.append(item)
                else:
                    originals.append(trial)
    if baseline:
        trials = sorted(originals, key=lambda item: (item.task_id, item.strategy, item.seed))
        original_report = Report(
            started_at=started,
            model=model.model_id,
            steps=8,
            seeds=seeds,
            jobs=1,
            trials=trials,
            overall=[summarize(trials, strategy)],
        )
        table = result_table(original_report)
        report: Report | ExpandedReport = original_report
    else:
        report = ExpandedReport(
            started_at=started,
            model=model,
            steps=8,
            seed=seeds[0],
            trials=expanded,
            categories={
                category: summarize_expanded([row for row in expanded if row.category == category])
                for category in sorted({row.category for row in expanded})
            },
            total=summarize_expanded(expanded),
        )
        table = expanded_table(report)
    (output / "table.txt").write_text("\n".join(table) + "\n", encoding="utf-8")
    (output / "summary.json").write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print("\n".join(table))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", choices=("baseline", "expanded", "development", "holdout"), required=True
    )
    parser.add_argument("--arm", choices=("A", "B", "C", "D", "E"), required=True)
    parser.add_argument("--features", nargs="*", choices=tuple(FEATURES), default=[])
    parser.add_argument("--seed", type=int, choices=RUN_SEEDS, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    official = args.suite in {"baseline", "expanded", "holdout"}
    if (
        (official and args.arm != "E")
        or (not official and args.arm == "E")
        or (args.features and args.arm != "E")
        or (args.suite == "holdout" and args.seed != HOLDOUT_SEED)
    ):
        parser.error("Use A–D for development and the selected E for official and hold-out runs.")
    if capture("git", "status", "--porcelain", "--untracked-files=no"):
        parser.error("Commit tracked source before starting a measured run.")
    profile = PROFILE
    config = load_config(profile, environ={})
    flags = set(args.features if args.arm == "E" else [args.arm])
    if (
        args.arm == "E"
        and sorted(flags) != json.loads((CACHE / "selection.json").read_bytes())["selected"]
    ):
        parser.error("Official runs require the sealed selected feature set.")
    if any(
        (
            config.agent.reasoning.test_adequacy,
            config.agent.reasoning.rewrite_recovery,
            config.agent.reasoning.audit_consistency,
        )
    ):
        parser.error("The Phase 1I experimental features must be disabled.")
    for arm, flag in FEATURES.items():
        setattr(config.agent.reasoning, flag, arm in flags)
    model = attest_llama(config.model)
    if (
        model.inference_artifact.sha256 != MODEL_SHA
        or model.context_length != 8192
        or not model.abliterated
        or model.inference_artifact.quantization != "Q4_K_M"
        or model.model_dump(mode="json") != json.loads((CACHE / "attestation.json").read_bytes())
    ):
        parser.error("Runtime attestation differs from the pinned server.")
    if config.agent.max_steps != 8 or inventory() != FROZEN:
        parser.error("Step budget or frozen inventory changed.")
    seeds = RUN_SEEDS if args.suite == "baseline" else (args.seed,)
    cases: tuple[Case, ...]
    if args.suite == "baseline":
        cases = CASES
    elif args.suite == "expanded":
        cases = EXPANDED_CASES
    elif args.suite == "holdout":
        if (CACHE / "holdout-started.json").exists() or args.output.exists():
            parser.error("The untouched hold-out can be started once.")
        cases = (*HOLDOUT_CASES, *IMPOSSIBLE_CASES)
    else:
        cases = tuple(
            case
            for case in DEVELOPMENT_CASES
            if args.arm == "A" or case.category in SCREENS[args.arm]
        )
    manifest = {
        "schema": 1,
        "git_revision": capture("git", "rev-parse", "HEAD"),
        "time_utc": datetime.now(UTC).isoformat(),
        "arm": args.arm,
        "suite": args.suite,
        "steps": 8,
        "workers": 1,
        "seeds": seeds,
        "case_ids": [case.id for case in cases],
        "fixture_fingerprints": FROZEN,
        "new_fixture_version": SUITE_VERSION,
        "fixture_seed": FIXTURE_SEED,
        "verifier": VERIFIER,
        "config_sha256": hashlib.sha256(profile.read_bytes()).hexdigest(),
        "effective_config_sha256": hashlib.sha256(config.model_dump_json().encode()).hexdigest(),
        "reasoning": config.agent.reasoning.model_dump(mode="json"),
        "model": model.model_dump(mode="json"),
        "verifier_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path("src/bea/verification") / name for name in ("oracle.py", "probe.py"))
        },
        "runtime": {
            **json.loads((CACHE / "runtime.json").read_bytes()),
            "docker_image": capture(
                "docker", "image", "inspect", config.execution.image, "--format", "{{.Id}}"
            ),
        },
    }
    with args.output.with_suffix(".manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    if args.suite == "holdout":
        with (CACHE / "holdout-started.json").open("x", encoding="utf-8") as stream:
            json.dump(
                {"output": str(args.output), "git_revision": manifest["git_revision"]}, stream
            )
    asyncio.run(
        run_cases(
            config, args.output.resolve(), model, seeds, cases, baseline=args.suite == "baseline"
        )
    )
    if inventory() != FROZEN:
        raise SystemExit("Frozen inventory changed during the run.")


if __name__ == "__main__":
    main()
