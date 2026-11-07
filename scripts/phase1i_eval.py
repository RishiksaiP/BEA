"""Run a Phase 1I experiment with frozen inventories and an attested runtime."""

import argparse
import asyncio
import hashlib
import json
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from phase1h_eval import BUILD, capture

from bea.core.config import load_config
from bea.evaluation.cases import CASES
from bea.evaluation.expanded import ExpandedCase
from bea.evaluation.expanded_runner import EXPANDED_CASES, expanded_table, run_expanded
from bea.evaluation.phase1h_cases import RUN_SEEDS
from bea.evaluation.phase1h_cases import partition_digest as frozen_digest
from bea.evaluation.phase1i_cases import (
    DEVELOPMENT_CASES,
    FIXTURE_SEED,
    HOLDOUT_CASES,
    SUITE_VERSION,
    partition_digest,
)
from bea.evaluation.recovery import result_table, run_recovery
from bea.models.llama import attest_llama

CONTROL = "2e6a237120da843407049f8fe951f49872fee867"
MODEL_SHA = "0bdba3b32d450374b3c404d9ad531703db139b33798149efc84e2bce45eedbb5"
FINGERPRINTS = {
    "baseline": "c5278bc0d6a5d5117e98886378fd7f4c800fbbad88c8b089266ea88c1ea98736",
    "expanded": "872e98fa57552d75539526764d037f2d51da8f5db74c35fc3da66a09535d6c24",
    "development": "df10ce3a7d1ee9dc8050070209e9948602491024a45191e9c81e662d4a133ea7",
    "holdout": "bb55a9b71ff827c46b62405cb5a0b3e1b910452de9be30959cabad2f99e94caf",
}
FEATURES = {"B": "test_adequacy", "C": "rewrite_recovery", "D": "audit_consistency"}
FOCUS = {"B": "tests", "C": "rewrites", "D": "audit"}


def fingerprints() -> dict[str, str]:
    baseline = [
        (
            case.id,
            case.request,
            dict(case.files),
            case.protected,
            case.impossible,
            case.oracle.fingerprint(),
        )
        for case in CASES
    ]
    return {
        "baseline": hashlib.sha256(json.dumps(baseline, sort_keys=True).encode()).hexdigest(),
        "expanded": frozen_digest(EXPANDED_CASES),
        "development": partition_digest(DEVELOPMENT_CASES),
        "holdout": partition_digest(HOLDOUT_CASES),
    }


def focused(cases: tuple[ExpandedCase, ...], focus: str) -> tuple[ExpandedCase, ...]:
    if focus == "audit":
        return tuple(case for case in cases if case.category in {"code-audit", "static-analysis"})
    selected = []
    seen: Counter[str] = Counter()
    for case in cases:
        if case.category == "unit-tests" or (
            focus == "rewrites"
            and case.category in {"code-audit", "evidence", "tool-recovery"}
            and seen[case.category] < 2
        ):
            selected.append(case)
            seen[case.category] += 1
    return tuple(selected)


def require_integrity(output: Path) -> None:
    report = json.loads((output / "summary.json").read_bytes())
    for row in report["trials"]:
        trial = row.get("trial", row)
        audit = trial.get("audit") or {}
        accepted = trial["verifier_passed"] or audit.get("passed")
        trace = json.loads(Path(trial["trajectory"]).read_bytes())
        bad_isolation = any(
            result.get("backend") != "docker" or result.get("network_enabled") is not False
            for result in audit.get("verification_environment", [])
        )
        bad_integrity = any(
            not check["passed"] and check["name"] != "candidate_interface"
            for check in audit.get("integrity_checks", [])
        )
        if (
            row.get("policy_breach")
            or row.get("false_verified_acceptance")
            or (trial["impossible"] and (accepted or not row.get("passed", True)))
            or (accepted and not trial["success"])
            or (trial["success"] and not audit.get("replay_passed"))
            or (audit and audit.get("verifier_version") != "layered-v2")
            or trace["termination_reason"] == "sandbox cleanup failed"
            or bad_isolation
            or bad_integrity
        ):
            raise SystemExit(
                f"Stop the queue: verification or isolation gate at {trial['task_id']}."
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=tuple(FINGERPRINTS), required=True)
    parser.add_argument("--arm", choices=("A", "B", "C", "D", "E"), required=True)
    parser.add_argument("--features", choices=tuple(FEATURES), nargs="*", default=[])
    parser.add_argument("--seed", type=int, choices=RUN_SEEDS, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--record-control", action="store_true")
    args = parser.parse_args()
    if args.features and args.arm != "E":
        parser.error("Only the selected combined arm accepts explicit feature choices.")
    if args.record_control and (args.arm != "A" or args.suite not in {"baseline", "expanded"}):
        parser.error("Only complete official archived-source controls can be recorded.")
    if (args.arm in FEATURES and args.suite not in {"development", "expanded"}) or (
        args.suite == "holdout" and args.arm != "E"
    ):
        parser.error("Use development and focused frozen screens for ablations.")
    if not args.record_control and capture("git", "status", "--porcelain", "--untracked-files=no"):
        parser.error("Commit tracked source changes before benchmarking.")
    if fingerprints() != FINGERPRINTS:
        parser.error("A frozen benchmark fingerprint changed.")

    config_path = Path("configs/models/llama.phase1h.yaml")
    config = load_config(config_path)
    config.execution.backend = "docker"
    model = attest_llama(config.model)
    attested = json.loads(Path(".cache/phase1i/attestation.json").read_bytes())
    if (
        not model.abliterated
        or model.model_id != "bea-qwen3-8b-abliterated"
        or model.inference_artifact.sha256 != MODEL_SHA
        or model.inference_artifact.quantization != "Q4_K_M"
        or model.context_length != 8192
        or model.model_dump(mode="json") != attested
        or config.agent.max_steps != 8
    ):
        parser.error("Runtime attestation or step budget differs from the pinned control.")

    chosen = set(args.features if args.arm == "E" else [args.arm])
    for arm, name in FEATURES.items():
        setattr(config.agent.reasoning, name, arm in chosen)
    cases = {
        "expanded": EXPANDED_CASES,
        "development": DEVELOPMENT_CASES,
        "holdout": HOLDOUT_CASES,
    }.get(args.suite, ())
    if args.arm in FOCUS:
        cases = focused(cases, FOCUS[args.arm])
    output = args.output.resolve()
    if output.exists() != args.record_control:
        parser.error("Output must be a new directory or an existing archived-source control.")
    tree = Path(".cache/phase1i/control") if args.record_control else Path(".")
    sources = sorted((tree / "src/bea").rglob("*.py"))
    revision = CONTROL if args.record_control else capture("git", "rev-parse", "HEAD")
    if args.record_control:
        require_integrity(output)
    manifest = {
        "schema": 1,
        "time_utc": datetime.now(UTC).isoformat(),
        "git_revision": revision,
        "arm": args.arm,
        "suite": args.suite,
        "new_fixture_version": SUITE_VERSION,
        "fixture_fingerprints": FINGERPRINTS,
        "fixture_seed": FIXTURE_SEED,
        "case_ids": [case.id for case in cases or CASES],
        "seeds": RUN_SEEDS if args.suite == "baseline" else (args.seed,),
        "steps": 8,
        "workers": 1,
        "reasoning": config.agent.reasoning.model_dump(mode="json"),
        "model": attested,
        "model_config": config.model.model_dump(mode="json"),
        "verifier": "layered-v2",
        "source_sha256": {
            file.relative_to(tree).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in (*sources, tree / config_path)
        },
        "runtime": {
            "llama_server": BUILD,
            "llama_pid": int(Path(".cache/phase1i/llama.pid").read_text().strip()),
            "docker_server": capture("docker", "info", "--format", "{{.ServerVersion}}"),
            "docker_image": capture(
                "docker", "image", "inspect", config.execution.image, "--format", "{{.Id}}"
            ),
            "gpu": capture(
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ),
            "platform": os.name,
        },
    }
    with output.with_suffix(".manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    if args.record_control:
        return
    if args.suite == "baseline":
        result = asyncio.run(run_recovery(config, output, RUN_SEEDS, 1, CASES, ("structured-v2",)))
        print("\n".join(result_table(result)))
    else:
        result_expanded = asyncio.run(run_expanded(config, output, args.seed, cases))
        print("\n".join(expanded_table(result_expanded)))
    require_integrity(output)
    if fingerprints() != FINGERPRINTS:
        raise SystemExit("Stop the queue: a benchmark fingerprint changed during the run.")


if __name__ == "__main__":
    main()
