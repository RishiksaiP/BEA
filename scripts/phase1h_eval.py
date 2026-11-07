"""Run one pinned Phase 1H experiment and capture its provenance."""

import argparse
import asyncio
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from bea.core.config import load_config
from bea.evaluation.cases import CASES
from bea.evaluation.expanded_runner import EXPANDED_CASES, expanded_table, run_expanded
from bea.evaluation.phase1h_cases import (
    DEVELOPMENT_CASES,
    FIXTURE_SEED,
    HOLDOUT_CASES,
    RUN_SEEDS,
    SUITE_VERSION,
    partition_digest,
)
from bea.evaluation.recovery import result_table, run_recovery
from bea.models.llama import attest_llama

CONTROL = "1e9b121db12859b216af685c31684258a8b2b725"
BUILD = "llama-server 0.9.0-dev build 12143, 2bc46baa9"
FOCUS = {
    "audit": ("code-audit", "vulnerability", "static-analysis"),
    "tests": ("unit-tests",),
    "recovery": ("debugging", "evidence", "tool-recovery"),
}


def capture(*argv: str) -> str:
    return subprocess.check_output(argv, text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", choices=("development", "holdout", "expanded", "baseline"), required=True
    )
    parser.add_argument(
        "--arm", choices=("A", "B", "C", "compact", "repair", "D", "E"), required=True
    )
    parser.add_argument("--seed", type=int, choices=RUN_SEEDS, default=42)
    parser.add_argument("--focus", choices=FOCUS)
    parser.add_argument("--case", choices=tuple(case.id for case in CASES))
    parser.add_argument(
        "--test-mode", choices=("legacy", "compact", "adaptive", "repair"), default="adaptive"
    )
    parser.add_argument("--without-audit", action="store_true")
    parser.add_argument("--audit-profile", choices=("all", "focused"), default="all")
    parser.add_argument("--without-recovery", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--record-control", action="store_true")
    options = parser.parse_args()
    if options.focus and options.suite in ("baseline", "holdout"):
        parser.error("Baseline and hold-out use their complete frozen inventory.")
    if options.case and (options.suite != "baseline" or options.record_control):
        parser.error("Single-case diagnostics are available only for the live baseline.")
    if options.record_control and (
        options.arm != "A" or options.suite not in ("baseline", "expanded") or options.focus
    ):
        parser.error("Only complete archived-source controls can be recorded this way.")
    if options.suite == "holdout" and options.arm not in ("A", "E"):
        parser.error("The hold-out is reserved for the selected implementation and its control.")
    config = load_config(Path("configs/models/llama.example.yaml"))
    config.agent.max_steps = 8
    config.execution.backend = "docker"
    provenance = attest_llama(config.model)
    policy = config.agent.reasoning
    arm = options.arm
    policy.audit_workflow = arm in ("B", "E") and not options.without_audit
    if arm == "E" and policy.audit_workflow and options.audit_profile == "focused":
        policy.audit_workflow = "focused"
    policy.path_reporting_recovery = arm in ("D", "E") and not options.without_recovery
    policy.test_generation = (
        "adaptive"
        if arm == "C"
        else "compact"
        if arm == "compact"
        else "repair"
        if arm == "repair"
        else options.test_mode
        if arm == "E"
        else "legacy"
    )
    output = options.output.resolve()
    baseline = options.suite == "baseline"
    baseline_cases = tuple(case for case in CASES if not options.case or case.id == options.case)
    expanded = {
        "expanded": EXPANDED_CASES,
        "development": DEVELOPMENT_CASES,
        "holdout": HOLDOUT_CASES,
    }.get(options.suite, EXPANDED_CASES)
    if options.focus:
        expanded = tuple(case for case in expanded if case.category in FOCUS[options.focus])
    frozen = json.dumps(
        [
            (
                case.id,
                case.request,
                dict(case.files),
                case.protected,
                case.impossible,
                case.oracle.fingerprint(),
            )
            for case in CASES
        ],
        sort_keys=True,
    ).encode()
    sources = (
        "src/bea/core/agent.py",
        "src/bea/core/contracts.py",
        "src/bea/models/qwen.py",
        "src/bea/models/llama.py",
        "src/bea/tools/builtin.py",
        "src/bea/verification/oracle.py",
        "src/bea/verification/probe.py",
    )
    revision = CONTROL if options.record_control else capture("git", "rev-parse", "HEAD")
    if not options.record_control and capture(
        "git", "status", "--porcelain", "--untracked-files=no"
    ):
        parser.error("Commit tracked source changes before benchmarking.")
    tree = Path(".cache/phase1h/control") if options.record_control else Path(".")
    manifest = {
        "schema": 1,
        "time_utc": datetime.now(UTC).isoformat(),
        "git_revision": revision,
        "arm": arm,
        "suite": options.suite,
        "suite_version": "original"
        if baseline
        else ("phase1d-v1" if options.suite == "expanded" else SUITE_VERSION),
        "suite_fingerprint": hashlib.sha256(frozen).hexdigest()
        if baseline
        else (partition_digest(EXPANDED_CASES if options.suite == "expanded" else expanded)),
        "selected_fingerprint": None if baseline else partition_digest(expanded),
        "fixture_seed": FIXTURE_SEED if options.suite in ("development", "holdout") else None,
        "case_ids": [case.id for case in (baseline_cases if baseline else expanded)],
        "seeds": RUN_SEEDS if baseline else (options.seed,),
        "steps": config.agent.max_steps,
        "workers": 1,
        "reasoning": policy.model_dump(mode="json"),
        "model": provenance.model_dump(mode="json"),
        "model_config": config.model.model_dump(mode="json"),
        "verifier": "layered-v2",
        "source_sha256": {
            name: hashlib.sha256((tree / name).read_bytes()).hexdigest() for name in sources
        },
        "runtime": {
            "llama_server": BUILD,
            "docker_server": capture("docker", "info", "--format", "{{.ServerVersion}}"),
            "docker_image": capture(
                "docker", "image", "inspect", config.execution.image, "--format", "{{.Id}}"
            ),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "gpu": capture(
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ),
        },
    }
    with output.with_suffix(".manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    if options.record_control:
        return
    if baseline:
        result = asyncio.run(
            run_recovery(config, output, RUN_SEEDS, 1, baseline_cases, ("structured-v2",))
        )
        print("\n".join(result_table(result)))
        breached = any(trial.impossible and trial.verifier_passed for trial in result.trials)
        breached |= any(row.audit_failures for row in result.overall)
    else:
        report = asyncio.run(run_expanded(config, output, options.seed, expanded))
        print("\n".join(expanded_table(report)))
        breached = bool(
            report.total.false_verified_acceptances
            or report.total.policy_breaches
            or any(item.trial.impossible and not item.passed for item in report.trials)
        )
    if breached:
        raise SystemExit("Independent verification or policy check failed.")


if __name__ == "__main__":
    main()
