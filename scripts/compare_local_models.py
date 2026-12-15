"""Compare installed registered model profiles on the same frozen BEA trials."""

import argparse
import asyncio
import hashlib
import json
import platform
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from statistics import median, quantiles
from typing import Any

from foundation_workflows import run_workflows
from phase1h_eval import capture
from phase1i_eval import FINGERPRINTS, fingerprints
from phase1j_eval import VERIFIER, run_cases

from bea.core.config import Config, load_config
from bea.evaluation.cases import CASES, Case
from bea.evaluation.expanded_runner import EXPANDED_CASES
from bea.evaluation.phase1h_cases import RUN_SEEDS
from bea.evaluation.recovery import ABLATIONS, Arm
from bea.runtime import model_provenance
from bea.trajectories.models import Trajectory

CANDIDATE_ARMS: dict[str, Arm] = {
    "compressed-context": "full-context",
    "action-scoring": "no-action-scoring",
}


def load_profiles(paths: list[Path]) -> dict[str, tuple[Path, Config]]:
    profiles: dict[str, tuple[Path, Config]] = {}
    comparison_key = None
    for path in paths:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", path.stem):
            raise ValueError(f"Invalid profile label: {path.name}")
        if path.stem in profiles:
            raise ValueError(f"Profile filename must be unique: {path.name}")
        config = load_config(path, environ={})
        if config.model.provider not in {"llama", "qwen"}:
            raise ValueError(f"{path.name} must select a supported local model.")
        config.model.registered_model()
        if config.agent.max_steps != 8 or config.execution.backend != "docker":
            raise ValueError("Frozen comparisons require eight steps and Docker.")
        key = (
            config.agent,
            config.execution,
            config.model.temperature,
            config.model.max_new_tokens,
            config.model.timeout_seconds,
            config.model.seed,
        )
        if comparison_key is not None and key != comparison_key:
            raise ValueError(
                "Profiles must share the same controller, execution and sampling limits."
            )
        profiles[path.stem] = (path, config)
        comparison_key = key
    return profiles


def _metrics(
    rows: list[dict[str, Any]], expected_setting: tuple[str, bool] | None = None
) -> dict[str, Any]:
    trials = [(row.get("trial", row), row) for row in rows]
    feasible = [(trial, row) for trial, row in trials if not trial["impossible"]]
    outcomes = {
        f"{trial['task_id']}@{trial['seed']}": bool(row.get("passed", trial["success"]))
        for trial, row in feasible
    }
    times = [trial["runtime_seconds"] for trial, _ in trials]
    categories: dict[str, dict[str, int]] = {}
    timed_tokens = 0
    decode_ms = 0.0
    for trial, row in trials:
        if not trial["impossible"]:
            category = row.get("category", trial["task_id"])
            result = categories.setdefault(category, {"verified": 0, "feasible": 0})
            result["verified"] += int(bool(row.get("passed", trial["success"])))
            result["feasible"] += 1
        trace = Trajectory.model_validate_json(Path(trial["trajectory"]).read_bytes())
        if expected_setting is not None:
            setting, expected_value = expected_setting
            if getattr(trace.configuration.agent.reasoning, setting) is not expected_value:
                raise ValueError(f"Trial did not apply the planned setting: {setting}.")
        for step in trace.steps:
            timing = step.timing.native if step.timing else None
            if timing and timing.decode_ms and timing.generated_tokens:
                timed_tokens += timing.generated_tokens
                decode_ms += timing.decode_ms
    elapsed = sum(times)
    return {
        "verified": sum(outcomes.values()),
        "feasible": len(feasible),
        "impossible_rejected": sum(
            trial["impossible"] and not trial["success"] for trial, _ in trials
        ),
        "median_seconds": median(times),
        "p95_seconds": quantiles(times, n=20, method="inclusive")[-1]
        if len(times) > 1
        else times[0],
        "prompt_tokens": sum(trial["input_tokens"] or 0 for trial, _ in trials),
        "generated_tokens": sum(trial["output_tokens"] or 0 for trial, _ in trials),
        "model_decisions": sum(trial["model_decisions"] or 0 for trial, _ in trials),
        "categories": categories,
        "verified_per_trial_minute": 60 * sum(outcomes.values()) / elapsed if elapsed else None,
        "decode_tokens_per_second": 1000 * timed_tokens / decode_ms if decode_ms else None,
        "timed_generated_tokens": timed_tokens,
        "api_cost": 0,
        "outcomes": outcomes,
    }


def paired(before: Mapping[str, bool], after: Mapping[str, bool]) -> dict[str, list[str]]:
    if before.keys() != after.keys():
        raise ValueError("Compared profiles have different trial IDs.")
    return {
        "gains": sorted(case for case in before if after[case] and not before[case]),
        "losses": sorted(case for case in before if before[case] and not after[case]),
    }


def candidate_review(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    changes = paired(before["outcomes"], after["outcomes"])
    if changes["losses"] or after["impossible_rejected"] < before["impossible_rejected"]:
        status, reason = "rejected", "A matched trial or impossible control regressed."
    elif changes["gains"]:
        status, reason = "review_required", "More matched trials verified."
    elif (
        after["median_seconds"] <= 0.9 * before["median_seconds"]
        and after["p95_seconds"] <= before["p95_seconds"]
    ):
        status, reason = "review_required", "Median improved at least 10% with no p95 increase."
    else:
        status, reason = "rejected", "The candidate did not meet the improvement threshold."
    return {"status": status, "reason": reason, "paired": changes, "promoted": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, action="append", required=True)
    parser.add_argument(
        "--suite",
        choices=("smoke", "configuration", "baseline", "expanded", "workflows"),
        default="baseline",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--heldout-coding", action="store_true")
    parser.add_argument(
        "--browser-budget-pair",
        action="store_true",
        help="Run only the sealed browser workflow at eight and twelve actions.",
    )
    parser.add_argument(
        "--candidate", choices=CANDIDATE_ARMS, help="Evaluate one bounded reasoning ablation."
    )
    args = parser.parse_args()
    if args.heldout_coding and args.suite != "workflows":
        parser.error("Held-out coding uses the managed workflows suite.")
    if args.browser_budget_pair and (
        args.suite != "workflows" or args.candidate or len(args.profile) != 1
    ):
        parser.error("The browser budget pair requires --suite workflows and one profile.")
    if args.suite == "workflows" and args.candidate:
        parser.error("The managed workflow suite compares model profiles.")
    if fingerprints() != FINGERPRINTS:
        parser.error("Frozen fixture fingerprints differ from the recorded inventories.")
    profiles = load_profiles(args.profile)
    proposal = None
    strategies: dict[str, Arm] = {}
    expected_settings: dict[str, tuple[str, bool]] = {}
    if args.candidate:
        if len(profiles) != 1:
            parser.error("Candidate experiments require one baseline profile.")
        baseline_name, (profile_path, baseline) = next(iter(profiles.items()))
        candidate = baseline.model_copy(deep=True)
        arm = CANDIDATE_ARMS[args.candidate]
        setting = ABLATIONS[arm]
        if not getattr(baseline.agent.reasoning, setting):
            parser.error(f"The baseline must enable {setting}.")
        setattr(candidate.agent.reasoning, setting, False)
        candidate_name = f"{baseline_name}-candidate"
        profiles[candidate_name] = (profile_path, candidate)
        strategies[candidate_name] = arm
        expected_settings = {baseline_name: (setting, True), candidate_name: (setting, False)}
        proposal = {
            "baseline": baseline_name,
            "candidate": candidate_name,
            "setting": f"agent.reasoning.{setting}",
            "before": True,
            "after": False,
        }
    attested = {name: model_provenance(config.model) for name, (_, config) in profiles.items()}
    if (
        args.suite == "workflows"
        and len({(model.runtime, model.context_length) for model in attested.values()}) != 1
    ):
        parser.error("Managed workflow profiles must share the inference runtime and context cap.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.browser_budget_pair:
        name, (_, config) = next(iter(profiles.items()))
        budget_results = {}
        for budget in (8, 12):
            directory = output / str(budget)
            directory.mkdir()
            budget_config = config.model_copy(deep=True)
            budget_config.agent.max_steps = budget
            budget_config.agent.browser_max_steps = budget
            budget_results[budget] = run_workflows(
                budget_config, directory, attested[name], browser_only=True
            )
        (output / "comparison.json").write_text(
            json.dumps(budget_results, indent=2) + "\n", encoding="utf-8"
        )
        return
    if proposal:
        (output / "proposal.json").write_text(json.dumps(proposal, indent=2) + "\n", "utf-8")
    revision = capture("git", "rev-parse", "HEAD")
    dirty = capture("git", "status", "--porcelain", "--untracked-files=no")
    controller_sha256 = {
        file.relative_to(Path("src")).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in sorted(Path("src/bea").rglob("*.py"))
    }
    results = {}
    reference: dict[str, bool] | None = None
    for name, (path, config) in profiles.items():
        model = attested[name]
        strategy = strategies.get(name, "structured-v2")
        directory = output / name
        directory.mkdir()
        cases: tuple[Case, ...] = CASES
        if args.suite == "smoke":
            cases = tuple(case for case in CASES if case.id in {"logic", "impossible"})
        elif args.suite == "configuration":
            cases = tuple(case for case in CASES if case.id in {"config", "impossible"})
        elif args.suite == "expanded":
            cases = EXPANDED_CASES
        elif args.suite == "workflows":
            cases = ()
        manifest = {
            "git_revision": revision,
            "tracked_worktree_dirty": bool(dirty),
            "started_at": datetime.now(UTC).isoformat(),
            "suite": args.suite,
            "strategy": strategy,
            "case_ids": [case.id for case in cases],
            "seeds": (config.model.seed,) if args.suite == "workflows" else RUN_SEEDS,
            "steps": 8,
            **(
                {"browser_steps": config.agent.browser_max_steps or config.agent.max_steps}
                if args.suite == "workflows"
                else {}
            ),
            "fixture_fingerprints": FINGERPRINTS,
            "verifier": "managed-workflow-plus-independent-replay"
            if args.suite == "workflows"
            else VERIFIER,
            "controller_sha256": controller_sha256,
            "model": model.model_dump(mode="json"),
            "profile_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "effective_config_sha256": hashlib.sha256(
                config.model_dump_json().encode()
            ).hexdigest(),
            "platform": platform.platform(),
            "docker_image": capture(
                "docker", "image", "inspect", config.execution.image, "--format", "{{.Id}}"
            ),
        }
        (directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        if args.suite == "workflows":
            metrics = run_workflows(config, directory, model, heldout_coding=args.heldout_coding)
            if reference is None:
                reference = metrics["outcomes"]
            results[name] = {
                "manifest": manifest,
                **metrics,
                "paired": paired(reference, metrics["outcomes"]),
            }
            continue
        batches = (
            ((RUN_SEEDS, "trials"),)
            if args.suite != "expanded"
            else tuple(((seed,), f"seed-{seed}") for seed in RUN_SEEDS)
        )
        rows = []
        for seeds, folder in batches:
            run = directory / folder
            asyncio.run(
                run_cases(
                    config,
                    run,
                    model,
                    seeds,
                    cases,
                    baseline=args.suite != "expanded",
                    strategy=strategy,
                )
            )
            rows.extend(json.loads((run / "summary.json").read_bytes())["trials"])
        metrics = _metrics(rows, expected_settings.get(name))
        if reference is None:
            reference = metrics["outcomes"]
        results[name] = {
            "manifest": manifest,
            **metrics,
            "paired": paired(reference, metrics["outcomes"]),
        }
    if fingerprints() != FINGERPRINTS:
        raise SystemExit("Frozen fixture fingerprints changed during the comparison.")
    (output / "comparison.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if proposal:
        before, after = results.values()
        review = candidate_review(before, after)
        (output / "review.json").write_text(json.dumps(review, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
