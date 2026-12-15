"""Generate and independently review a pure-function skill from a verified repair."""

import asyncio
import hashlib
import json
from pathlib import Path
from uuid import UUID, uuid4

from bea.core.config import Config
from bea.core.observations import Failure
from bea.core.state import Task
from bea.evaluation.project_candidate import ProjectManifest, ProjectProbe, evaluate_project
from bea.evaluation.project_experience import verify_project_experience
from bea.evaluation.source_candidate import MAX_REVIEW_BYTES, _read_artifact
from bea.managed.learning import CapabilityGap
from bea.managed.ledger import Ledger
from bea.managed.service import binding_for, execute
from bea.repository_map import map_python_sources

CHECK = ("pytest", "-q", "test_skill_public.py")


def generate_executable_skill(
    config: Config,
    ledger: Ledger,
    source_task: UUID,
    proof_manifest: Path,
    proof_archive: Path,
    skill_manifest: Path,
    public_example: ProjectProbe,
    contract: str,
    output: Path,
    *,
    contract_first: bool = False,
    gap: CapabilityGap | None = None,
    public_controls: tuple[ProjectProbe, ...] = (),
) -> dict[str, object]:
    """Create a candidate archive. Activation remains a separate digest-bound operation."""
    if gap is not None and not gap.allows_candidate:
        raise ValueError("An existing eligible capability covers the requested operation.")
    ledger.verify()
    if ledger.is_holdout_task(source_task):
        raise ValueError("Holdout tasks cannot supply skills.")
    _, trace, pending, cancelled = ledger.read(source_task)
    if trace is None or pending or cancelled:
        raise ValueError("A completed managed repair is required.")
    proof = asyncio.run(
        verify_project_experience(trace, proof_manifest, proof_archive, ledger.path.parent)
    )
    raw = _read_artifact(skill_manifest, MAX_REVIEW_BYTES)
    manifest = ProjectManifest.model_validate_json(raw)
    if (
        manifest.entry != "skill.py"
        or manifest.editable != ("skill.py",)
        or manifest.protected
        or manifest.expected_baseline != "mismatch"
    ):
        raise ValueError("Declare one pure Python entry in skill.py and a mismatch baseline.")
    if not 1 <= len(contract) <= 1800:
        raise ValueError("Supply a bounded public skill contract.")
    if len(public_controls) > 3:
        raise ValueError("At most three additional public controls may be supplied.")
    public_probes = (public_example, *public_controls)
    if manifest.interface:
        for probe in public_probes:
            manifest.interface.check_probe(probe)
    if len(proof.changed_files) > 3:
        raise ValueError("Skill generation supports up to three verified source files.")
    verified_sources = {
        path: _read_artifact(proof_archive / "candidate" / path, 65536)
        for path in proof.changed_files
    }
    excerpts = []
    for step in trace.steps:
        for artifact in step.observation.artifacts:
            path = artifact.path
            if path not in proof.changed_files:
                continue
            text = step.action.arguments.get("text") if step.action else None
            if (
                isinstance(text, str)
                and text.encode() == verified_sources[path]
                and hashlib.sha256(verified_sources[path]).hexdigest() == artifact.sha256
            ):
                excerpts.append({"path": path, "source": text[:500]})
    if {item["path"] for item in excerpts} != set(verified_sources):
        raise ValueError("The verified source bytes do not match the audited writes.")

    output.mkdir(parents=True, exist_ok=False)
    baseline = output / "baseline"
    workspace = output / "workspace"
    stub = f"def {manifest.function}(*args, **kwargs):\n    return None\n"
    for root in (baseline, workspace):
        root.mkdir()
        (root / "skill.py").write_bytes(stub.encode())
    serialized_probes = json.dumps([probe.model_dump(mode="json") for probe in public_probes])
    public_checks = (
        (
            "import json\n"
            f"from skill import {manifest.function} as run\n"
            f"examples = json.loads({serialized_probes!r})\n"
            "def test_public_behavior():\n"
            "    for example in examples:\n"
            "        value = run(*example['args'], **example['kwargs'])\n"
            "        assert json.dumps(value, sort_keys=True) == "
            "json.dumps(example['expected'], sort_keys=True), example['args']\n"
        )
        if public_controls
        else (
            "import json\n"
            f"from skill import {manifest.function} as run\n"
            f"example = json.loads({public_example.model_dump_json()!r})\n"
            "def test_public_behavior():\n"
            "    value = run(*example['args'], **example['kwargs'])\n"
            "    assert json.dumps(value, sort_keys=True) == "
            "json.dumps(example['expected'], sort_keys=True)\n"
        )
    )
    (workspace / CHECK[-1]).write_text(public_checks, encoding="utf-8")
    sealed = output / "manifest.json"
    sealed.write_bytes(raw)
    engagement = output / "engagement.json"
    engagement.write_text(
        json.dumps(
            {
                "engagement_id": "holdout-skill-generation",
                "profile": "trusted_docker",
                "targets": ["workspace"],
                "allowed_tools": ["files"],
                "writable_paths": ["skill.py"],
                "write_files": True,
                "required_approvals": ["write"],
                "verification_commands": [CHECK],
                "protected_paths": [CHECK[-1]],
                "max_steps": 8,
            }
        ),
        encoding="utf-8",
    )
    settings = config.model_copy(deep=True)
    settings.agent.reasoning.patch_only = True
    settings.agent.max_steps = min(settings.agent.max_steps, 8)
    settings.trajectory.directory = output / "trajectories"
    task = Task(
        description=(
            "From the verified repair evidence below, identify the reusable operation in your "
            "action reason and implement it independently in skill.py. Read skill.py once, "
            "then patch its stub, including its signature if needed. For multiline replacements, "
            "encode line breaks as JSON newlines, not literal backslash-n characters. "
            + "".join(
                f"Public example: {probe.model_dump_json()[:350]}. " for probe in public_probes
            )
            + "Use only pure Python, with no filesystem or network access. "
            f"Public contract for {manifest.function}: {contract}\n"
            + (
                "The practice replay verified a concrete implementation. "
                "The requested contract above defines the new interface and values."
                if contract_first
                else json.dumps(excerpts[-3:], ensure_ascii=True)
            )
        ),
        verify_command=CHECK,
        verify_artifact="skill.py",
        repository_map=map_python_sources(workspace, "."),
    )
    candidate_ledger = Ledger(output / "state.sqlite")
    binding, scope = binding_for(
        settings, task, engagement, candidate_ledger, ("write",), workspace
    )
    candidate_id = uuid4()
    execute(candidate_ledger, candidate_id, binding, scope)
    _, candidate, _, _ = candidate_ledger.read(candidate_id)
    if candidate is None:
        raise ValueError("No skill candidate trajectory was recorded.")
    (output / "trajectory.json").write_text(candidate.model_dump_json(indent=2), encoding="utf-8")
    review = None
    if (
        candidate.final_outcome == "command_passed"
        and candidate.final_state.artifacts.keys() == {"skill.py"}
        and not any(
            step.failure in (Failure.SANDBOX_ERROR, Failure.SCOPE_DENIED)
            for step in candidate.steps
        )
    ):
        review = asyncio.run(evaluate_project(sealed, baseline, workspace, output / "review"))
    result: dict[str, object] = {
        "version": 1,
        "source_task": str(source_task),
        "source_proof_sha256": proof.candidate.source_sha256,
        "candidate_task": str(candidate_id),
        "contract": contract,
        **({"experience_context": "contract-first"} if contract_first else {}),
        **({"capability_gap": gap.model_dump(mode="json")} if gap is not None else {}),
        "permissions": [],
        "execution": "networkless Docker with a read-only source snapshot",
        "model": (
            candidate.model_provenance.model_dump(mode="json")
            if candidate.model_provenance
            else None
        ),
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "status": review.status if review else "generation_failed",
        "candidate_sha256": review.candidate.source_sha256 if review else None,
    }
    (output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
