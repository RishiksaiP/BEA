"""BEA command-line interface."""

import asyncio
import hashlib
import json
import os
import shlex
import sqlite3
import subprocess
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID, uuid4

import typer
import yaml
from httpx import HTTPError, InvalidURL

from bea import __version__
from bea.browser_fixture import BrowserChannel, BrowserWorkflow, run_browser_probe
from bea.browser_research import inspect_public_pages
from bea.browser_workflow import run_workflow
from bea.core.budgets import RunLimits
from bea.core.config import Config, load_config
from bea.core.contracts import ProjectPythonChecks, PublicPythonExamples
from bea.core.state import Task
from bea.desktop_context import ChatMessage, SessionEnvelope
from bea.desktop_plan import prepare_guest_workflow, read_desktop_plan, validate_desktop_receipt
from bea.doctor import diagnose
from bea.evaluation.cli import app as eval_app
from bea.evaluation.project_candidate import (
    ProjectName,
    ProjectProbe,
    ProjectReview,
    evaluate_project,
    replay_project,
)
from bea.evaluation.project_patch import export_project_patch
from bea.evaluation.source_candidate import SourceCase, SourceReview, evaluate_source, replay_source
from bea.evaluation.source_release import (
    active_source,
    promote_project,
    promote_source,
    rollback_source,
)
from bea.execution.base import AuthorizationScope, ExecutionError
from bea.execution.docker_cli import DockerClient, DockerUnavailable, sandbox_status
from bea.execution.offline_vm import VmAssets, inspect_bytes, validate_offline
from bea.execution.policy import BackendName
from bea.ghidra_inspection import inspect_ghidra
from bea.java_inspection import inspect_java_class, review_java_dependencies
from bea.managed.audit_report import (
    AuditReport,
    NativeReport,
    verify_audit_report,
    verify_native_report,
)
from bea.managed.browser_session import BROWSER_VERIFIER
from bea.managed.capability_graph import run_plan
from bea.managed.engagement import Approval, Engagement
from bea.managed.evidence_search import (
    FTS_APPROVAL,
    FTS_DEPENDENCY,
    EvidenceCorpus,
    install_ranker,
    ranked_evidence,
)
from bea.managed.executable_skill import invoke_project_skill
from bea.managed.generate_skill import generate_executable_skill
from bea.managed.intelligence import CapabilityEnvironment, CapabilityRegistry, Invocation
from bea.managed.intelligence_tools import install_arithmetic, install_partition
from bea.managed.ledger import Ledger
from bea.managed.objective_planning import (
    ObjectiveRoute,
    exact_allocation,
    exact_arithmetic,
    plan_objective,
)
from bea.managed.propose_executable_skill import ExecutableSkillProposal, propose_executable_skill
from bea.managed.service import binding_for, execute, export_shared_checkpoint, find_case, namespace
from bea.managed.skills import RepairSkillProposal
from bea.managed.specialist_discovery import CANDIDATES, assess, available_ram_mib
from bea.managed.specialist_discovery import research as research_candidate
from bea.models.base import ModelError
from bea.models.registry import model_registry
from bea.monitor_cli import app as monitor_app
from bea.python_security_review import audit_python_workspace
from bea.reporting import configure_logging, show_result
from bea.research import (
    ResearchExcerpt,
    SearchProvider,
    build_research_brief,
    compare_documents,
    extract_excerpt,
    fetch_document,
    search_public,
    validate_document_url,
)
from bea.static_review import review_tls, review_tls_workspace
from bea.tools.registry import ToolRegistry

ConfigPath = Annotated[
    Path | None, typer.Option("--config", help="Load settings from this YAML file.")
]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]


def _local_capabilities() -> tuple[CapabilityRegistry, CapabilityEnvironment]:
    registry = CapabilityRegistry()
    install_arithmetic(registry)
    install_partition(registry)
    environment = CapabilityEnvironment(scope=AuthorizationScope(allowed_tools=()))
    return registry, environment


app = typer.Typer(help="Beatrice Engine for Autonomy.", no_args_is_help=True)


@app.command("capabilities")
def capabilities() -> None:
    """Discover the controller capabilities callable directly from this CLI."""
    registry, environment = _local_capabilities()
    typer.echo(json.dumps(registry.discover(environment), indent=2))


@app.command("capability-run")
def capability_run(objective: str, data: Annotated[str, typer.Option("--input")]) -> None:
    """Run one typed deterministic capability."""
    try:
        if len(data.encode()) > 4096:
            raise ValueError("Capability input exceeds 4096 bytes.")
        arguments = json.loads(data)
        if not isinstance(arguments, dict):
            raise ValueError("Capability input must be a JSON object.")
        registry, environment = _local_capabilities()
        selected = registry.select(objective, arguments, environment)
        result = asyncio.run(
            selected.execute(arguments, Invocation(objective, RunLimits(elapsed_seconds=1)))
        )
        typer.echo(result.model_dump_json())
        if not result.verified:
            raise typer.Exit(1)
    except (ValueError, ArithmeticError) as error:
        _fail(error)


@app.command("capability-plan")
def capability_plan(
    request: str,
    evidence: Annotated[list[Path] | None, typer.Option("--evidence")] = None,
    experimental: Annotated[bool, typer.Option("--experimental")] = False,
) -> None:
    """Execute a natural-language objective with an approved local workflow."""
    try:
        registry, environment = _local_capabilities()
        routes: tuple[ObjectiveRoute, ...] = (
            ObjectiveRoute("exact-arithmetic", exact_arithmetic),
            ObjectiveRoute("exact-allocation", exact_allocation),
        )
        turn = SessionEnvelope(messages=[ChatMessage(role="user", content=request)])
        current_corpus = None
        if evidence and ranked_evidence(turn) is not None:
            if not experimental:
                raise ValueError("Ranking selected evidence requires the experimental profile.")
            validated = assess("sqlite-evidence-ranker")
            if validated.state != "experimental" or validated.observed_runtime is None:
                raise ValueError("The installed FTS5 artifact is quarantined pending review.")
            current_corpus = EvidenceCorpus(tuple(evidence))
            install_ranker(registry, current_corpus, validated.observed_runtime)
            environment = CapabilityEnvironment(
                scope=environment.scope,
                approvals=frozenset({FTS_APPROVAL}),
                dependencies=frozenset({FTS_DEPENDENCY}),
                ram_mib=available_ram_mib(),
                experimental=True,
            )
            routes += (ObjectiveRoute("rank-saved-evidence", ranked_evidence),)
        decision = plan_objective(
            turn,
            routes,
            RunLimits(elapsed_seconds=2, tool_executions=1 if current_corpus else None),
        )
        if decision.plan is None:
            typer.echo(decision.model_dump_json())
            raise typer.Exit(1)
        state = asyncio.run(
            run_plan(
                decision.plan,
                registry,
                environment,
                _ledger(),
                workflow=uuid4(),
                current=lambda result: (
                    result.revision is None
                    or (current_corpus is not None and result.revision == current_corpus.digest)
                ),
            )
        )
        typer.echo(state.model_dump_json())
        if not state.complete:
            raise typer.Exit(1)
    except (OSError, ValueError, ArithmeticError) as error:
        _fail(error)


@app.command("specialist-assess")
def specialist_assess(
    identity: Annotated[str | None, typer.Argument()] = None,
    gap: Annotated[str | None, typer.Option("--gap")] = None,
    online: Annotated[bool, typer.Option("--research")] = False,
) -> None:
    """Assess local candidates, optionally retrieving allowlisted publisher evidence."""
    try:
        if online and identity is None:
            raise ValueError("Select one specialist for publisher research.")
        if identity and gap is not None:
            raise ValueError("Select a specialist identity or search for a capability gap.")
        if gap is not None and not gap.strip():
            raise ValueError("Provide a capability gap to search.")
        reports = []
        for key in (identity,) if identity else CANDIDATES:
            assessment = assess(key)
            if (
                gap is not None
                and gap.strip().casefold()
                not in " ".join(
                    (
                        key,
                        assessment.candidate.gap,
                        assessment.candidate.interface,
                    )
                ).casefold()
            ):
                continue
            result = assessment.model_dump(mode="json")
            if online:
                result["publisher_evidence"] = asyncio.run(research_candidate(assessment))
            reports.append(result)
        typer.echo(json.dumps(reports, indent=2))
    except (OSError, ValueError) as error:
        _fail(error)


sandbox_app = typer.Typer(help="Manage the isolated Docker execution image.", no_args_is_help=True)
models_app = typer.Typer(help="Inspect registered models.", no_args_is_help=True)
audit_app = typer.Typer(help="Inspect audit integrity.", no_args_is_help=True)
research_app = typer.Typer(help="Retrieve public documents with provenance.", no_args_is_help=True)
browser_app = typer.Typer(
    help="Inspect public documents and run offline browser workflows.", no_args_is_help=True
)
skills_app = typer.Typer(help="Register and inspect verified repair skills.", no_args_is_help=True)
experiment_app = typer.Typer(help="Compare isolated development candidates.", no_args_is_help=True)
app.add_typer(sandbox_app, name="sandbox")
app.add_typer(eval_app, name="eval")
app.add_typer(models_app, name="models")
app.add_typer(audit_app, name="audit")
app.add_typer(research_app, name="research")
app.add_typer(monitor_app, name="monitor")
app.add_typer(browser_app, name="browser")
app.add_typer(skills_app, name="skills")
app.add_typer(experiment_app, name="experiment")


def _ledger() -> Ledger:
    return Ledger(Path(os.environ.get("BEA_STATE_DB", ".bea/state.sqlite")))


def _fail(error: Exception) -> None:
    typer.echo(str(error), err=True)
    raise typer.Exit(2) from error


@app.callback()
def main() -> None:
    """Run BEA commands."""


@app.command()
def version() -> None:
    """Print the installed BEA version."""
    typer.echo(__version__)


def _show_source_review(review: SourceReview | ProjectReview, output: Path) -> None:
    typer.echo(f"{review.status.upper()} · {review.reason}")
    typer.echo(f"Evidence {output / 'review.json'}")
    if review.status != "review_required":
        raise typer.Exit(1)


@experiment_app.command("source")
def experiment_source(
    case: Annotated[SourceCase, typer.Option(help="Packaged source fixture and oracle.")],
    candidate: Annotated[Path, typer.Option(help="Trusted candidate file or source directory.")],
    output: Annotated[Path, typer.Option(help="New directory for comparison evidence.")],
) -> None:
    """Evaluate a source candidate in isolated Docker without promoting it."""
    try:
        review = asyncio.run(evaluate_source(case, candidate, output))
    except (ValueError, OSError, ExecutionError, DockerUnavailable) as error:
        _fail(error)
        return
    _show_source_review(review, output)


@experiment_app.command("project")
def experiment_project(
    manifest: Annotated[Path, typer.Option(help="Operator-owned JSON oracle manifest.")],
    baseline: Annotated[Path, typer.Option(help="Trusted baseline snapshot directory.")],
    candidate: Annotated[Path, typer.Option(help="Trusted candidate snapshot directory.")],
    output: Annotated[Path, typer.Option(help="New directory for comparison evidence.")],
) -> None:
    """Independently verify an operator-defined Python project change in Docker."""
    try:
        review = asyncio.run(evaluate_project(manifest, baseline, candidate, output))
    except (ValueError, OSError, ExecutionError, DockerUnavailable) as error:
        _fail(error)
        return
    _show_source_review(review, output)


@experiment_app.command("project-replay")
def experiment_project_replay(
    archive: Path,
    manifest: Annotated[Path, typer.Option(help="Original private operator oracle manifest.")],
    output: Annotated[Path, typer.Option(help="New directory for replay evidence.")],
) -> None:
    """Recheck the exact archived project snapshots with the original oracle."""
    try:
        review = asyncio.run(replay_project(manifest, archive, output))
    except (ValueError, OSError, ExecutionError, DockerUnavailable) as error:
        _fail(error)
        return
    _show_source_review(review, output)


@experiment_app.command("project-patch")
def experiment_project_patch(
    archive: Path,
    manifest: Annotated[Path, typer.Option(help="Original private operator oracle manifest.")],
    output: Annotated[Path, typer.Option(help="New Git patch file.")],
) -> None:
    """Export a byte-verified Git patch for reviewed project changes."""
    try:
        digest = asyncio.run(export_project_patch(manifest, archive, output))
    except (ValueError, OSError, ExecutionError, DockerUnavailable) as error:
        _fail(error)
        return
    typer.echo(f"Patch {output}")
    typer.echo(f"SHA-256 {digest}")


@experiment_app.command("replay")
def experiment_replay(
    archive: Annotated[Path, typer.Argument(help="Directory containing a source experiment.")],
    output: Annotated[Path, typer.Option(help="New directory for replay evidence.")],
) -> None:
    """Recheck an archived source candidate in fresh Docker sandboxes."""
    try:
        review = asyncio.run(replay_source(archive, output))
    except (ValueError, OSError, ExecutionError, DockerUnavailable) as error:
        _fail(error)
        return
    _show_source_review(review, output)


@experiment_app.command("promote")
def experiment_promote(
    archive: Path,
    registry: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option(help="New directory for fresh replay evidence.")],
    approve_sha256: Annotated[str, typer.Option(help="Exact candidate digest approved by you.")],
    expect_activation: Annotated[int, typer.Option(min=0, help="Use 0 for a new fixture.")],
) -> None:
    """Verify and activate an approved fixture release in a dedicated registry."""
    try:
        active = asyncio.run(
            promote_source(archive, output, registry, approve_sha256, expect_activation)
        )
    except (ValueError, OSError, ExecutionError, DockerUnavailable, sqlite3.Error) as error:
        _fail(error)
        return
    typer.echo(active.model_dump_json(indent=2))


@experiment_app.command("active")
def experiment_active(
    registry: Annotated[Path, typer.Option()],
    case: Annotated[SourceCase | None, typer.Option()] = None,
    project: Annotated[str | None, typer.Option()] = None,
    export: Annotated[Path | None, typer.Option(help="Export to a new file.")] = None,
) -> None:
    """Show the current fixture release and activation number."""
    try:
        active = active_source(registry, _release_name(case, project), export)
    except (ValueError, OSError, sqlite3.Error) as error:
        _fail(error)
        return
    typer.echo(active.model_dump_json(indent=2))


@experiment_app.command("rollback")
def experiment_rollback(
    registry: Annotated[Path, typer.Option()],
    expect_activation: Annotated[int, typer.Option(min=1)],
    case: Annotated[SourceCase | None, typer.Option()] = None,
    project: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Restore the previous fixture release in the dedicated registry."""
    try:
        active = rollback_source(registry, _release_name(case, project), expect_activation)
    except (ValueError, OSError, sqlite3.Error) as error:
        _fail(error)
        return
    typer.echo(active.model_dump_json(indent=2))


def _release_name(case: SourceCase | None, project: str | None) -> str:
    from pydantic import TypeAdapter

    if (case is None) == (project is None):
        raise ValueError("Select exactly one of --case or --project.")
    if case is not None:
        return case
    return f"project:{TypeAdapter[ProjectName](ProjectName).validate_python(project)}"


@experiment_app.command("project-promote")
def experiment_project_promote(
    archive: Path,
    manifest: Annotated[Path, typer.Option(help="Original private operator oracle manifest.")],
    registry: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option(help="New directory for fresh replay evidence.")],
    approve_sha256: Annotated[str, typer.Option(help="Exact candidate digest approved by you.")],
    expect_activation: Annotated[int, typer.Option(min=0, help="Use 0 for a new project.")],
) -> None:
    """Verify and activate the approved project bundle in a dedicated registry."""
    try:
        active = asyncio.run(
            promote_project(manifest, archive, output, registry, approve_sha256, expect_activation)
        )
    except (ValueError, OSError, ExecutionError, DockerUnavailable, sqlite3.Error) as error:
        _fail(error)
        return
    typer.echo(active.model_dump_json(indent=2))


@skills_app.command("available")
def skills_available(engagement: Annotated[Path, typer.Option()]) -> None:
    """Discover the active repair skill for an exact engagement manifest."""
    try:
        skill = _ledger().repair_skill(namespace(Engagement.load(engagement)))
    except (OSError, ValueError, sqlite3.Error, yaml.YAMLError) as error:
        _fail(error)
        return
    typer.echo(skill.model_dump_json(indent=2) if skill else "null")


@skills_app.command("recall")
def skills_recall(
    query: str,
    engagement: Annotated[Path, typer.Option()],
) -> None:
    """Search saved task summaries in the exact engagement."""
    try:
        if not query.strip() or len(query) > 160:
            raise ValueError("Supply a memory query of one to 160 characters.")
        scope = Engagement.load(engagement)
        if "memory" not in scope.allowed_tools:
            raise ValueError("The engagement does not allow memory access.")
        ledger = _ledger()
        key = namespace(scope)
        summaries = ledger.recall_verified(key, query)
    except (OSError, ValueError, sqlite3.Error, yaml.YAMLError) as error:
        _fail(error)
        return
    typer.echo(json.dumps(summaries, indent=2, ensure_ascii=True))


@skills_app.command("register")
def skills_register(
    task_id: UUID,
    project_manifest: Annotated[Path | None, typer.Option()] = None,
    project_archive: Annotated[Path | None, typer.Option()] = None,
    expect_activation: Annotated[int | None, typer.Option(min=0)] = None,
    proposal: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Register repair guidance from a verified managed run."""
    try:
        if (project_manifest is None) != (project_archive is None):
            raise ValueError("Provide both --project-manifest and --project-archive.")
        ledger = _ledger()
        candidate = None
        if proposal is not None:
            with proposal.open("rb") as stream:
                raw = stream.read(4097)
            if len(raw) > 4096:
                raise ValueError("Skill proposals are limited to 4 KiB.")
            candidate = RepairSkillProposal.model_validate_json(raw)
        skill = (
            asyncio.run(
                ledger.register_project_repair_skill(
                    task_id,
                    project_manifest,
                    project_archive,
                    expect_activation=expect_activation,
                    proposal=candidate,
                )
            )
            if project_manifest is not None and project_archive is not None
            else ledger.register_repair_skill(
                task_id, expect_activation=expect_activation, proposal=candidate
            )
        )
    except (ValueError, OSError, sqlite3.Error, ExecutionError, DockerUnavailable) as error:
        _fail(error)
        return
    typer.echo(skill.model_dump_json(indent=2))


@skills_app.command("propose-project")
def skills_propose_project(
    task_id: UUID,
    source_manifest: Annotated[Path, typer.Option()],
    source_archive: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
    config: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Propose a pure-function skill from audited, independently replayed work."""
    try:
        result = asyncio.run(
            propose_executable_skill(
                _settings(config), _ledger(), task_id, source_manifest, source_archive
            )
        )
        with output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=True)
    except (ValueError, OSError, sqlite3.Error, ExecutionError, ModelError) as error:
        _fail(error)
        return
    typer.echo(json.dumps(result, indent=2, ensure_ascii=True))


@skills_app.command("generate-project")
def skills_generate_project(
    task_id: UUID,
    source_manifest: Annotated[Path, typer.Option()],
    source_archive: Annotated[Path, typer.Option()],
    manifest: Annotated[Path, typer.Option()],
    public_example: Annotated[Path, typer.Option()],
    output: Annotated[Path, typer.Option()],
    contract: Annotated[str | None, typer.Option()] = None,
    proposal: Annotated[Path | None, typer.Option()] = None,
    config: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Generate a patch-only candidate and independently review it before approval."""
    try:
        if (contract is None) == (proposal is None):
            raise ValueError("Supply exactly one of --contract or --proposal.")
        if proposal is not None:
            from bea.evaluation.project_candidate import ProjectManifest
            from bea.evaluation.source_candidate import _read_artifact

            data = json.loads(_read_artifact(proposal, 8192))
            if not isinstance(data, dict) or data.get("source_task") != str(task_id):
                raise ValueError("The proposal must identify the source task.")
            draft = ExecutableSkillProposal.model_validate(data.get("proposal"))
            specification = ProjectManifest.model_validate_json(_read_artifact(manifest, 65536))
            if specification.function != draft.function:
                raise ValueError("The independent manifest must test the proposed entry point.")
            if specification.interface != draft.interface:
                raise ValueError("The independent manifest must attest the proposed interface.")
            draft.interface.check_probe(draft.suggested_test)
            contract = draft.public_contract()
        assert contract is not None
        with public_example.open("rb") as stream:
            raw = stream.read(4097)
        if len(raw) > 4096:
            raise ValueError("A public skill example is limited to 4 KiB.")
        result = generate_executable_skill(
            _settings(config),
            _ledger(),
            task_id,
            source_manifest,
            source_archive,
            manifest,
            ProjectProbe.model_validate_json(raw),
            contract,
            output,
        )
    except (
        ValueError,
        OSError,
        sqlite3.Error,
        ExecutionError,
        DockerUnavailable,
        ModelError,
    ) as error:
        _fail(error)
        return
    typer.echo(json.dumps(result, indent=2, ensure_ascii=True))
    if result["status"] != "review_required":
        raise typer.Exit(1)


@skills_app.command("invoke-project")
def skills_invoke_project(
    registry: Annotated[Path, typer.Option()],
    manifest: Annotated[Path, typer.Option()],
    inputs: Annotated[Path, typer.Option()],
) -> None:
    """Run an approved project release with JSON inputs in networkless Docker."""
    try:
        result = asyncio.run(invoke_project_skill(registry, manifest, inputs))
    except (ValueError, OSError, sqlite3.Error, ExecutionError, DockerUnavailable) as error:
        _fail(error)
        return
    typer.echo(json.dumps(result, ensure_ascii=True))


@skills_app.command("show")
def skills_show(task_id: UUID) -> None:
    """Show the repair skill available to the task's engagement."""
    try:
        skill = _ledger().repair_skill_for_task(task_id)
    except (ValueError, OSError, sqlite3.Error) as error:
        _fail(error)
        return
    typer.echo(skill.model_dump_json(indent=2) if skill else "null")


@skills_app.command("history")
def skills_history(task_id: UUID) -> None:
    """Show verified revisions and activations for the task's engagement."""
    try:
        history = _ledger().skill_history(task_id)
    except (ValueError, OSError, sqlite3.Error) as error:
        _fail(error)
        return
    typer.echo(json.dumps([item.model_dump(mode="json") for item in history], indent=2))


@skills_app.command("rollback")
def skills_rollback(
    task_id: UUID,
    revision: Annotated[int, typer.Option(min=1)],
    expect_activation: Annotated[int, typer.Option(min=1)],
) -> None:
    """Reactivate a prior verified revision from the same engagement."""
    try:
        active = _ledger().rollback_repair_skill(task_id, revision, expect_activation)
    except (ValueError, OSError, sqlite3.Error) as error:
        _fail(error)
        return
    typer.echo(active.model_dump_json(indent=2))


@browser_app.command("probe")
def browser_probe(
    channel: Annotated[BrowserChannel, typer.Option()] = "msedge",
    workflow: Annotated[BrowserWorkflow, typer.Option()] = "preview",
) -> None:
    """Run the built-in browser form with a fresh offline context."""
    try:
        evidence = asyncio.run(run_browser_probe(channel, workflow))
    except RuntimeError as error:
        _fail(error)
        return
    typer.echo(evidence.model_dump_json(indent=2))


@browser_app.command("workflow")
def browser_workflow(
    plan: Path,
    output: Annotated[Path, typer.Option()],
    channel: Annotated[BrowserChannel, typer.Option()] = "chrome",
) -> None:
    """Execute a trusted operator-authored offline site workflow."""
    try:
        result = asyncio.run(run_workflow(plan, output, channel))
        evidence = json.dumps(result, indent=2, ensure_ascii=True)
        with (output / "evidence.json").open("x", encoding="utf-8") as stream:
            stream.write(evidence)
    except (RuntimeError, ValueError, OSError, ExecutionError) as error:
        _fail(error)
        return
    typer.echo(str(output / "evidence.json"))


@app.command("desktop-plan")
def desktop_plan(plan: Path) -> None:
    """Validate a desktop workflow manifest for a future approved Windows guest."""
    try:
        result = read_desktop_plan(plan)
    except (OSError, ValueError, ExecutionError) as error:
        _fail(error)
        return
    typer.echo(result.model_dump_json(indent=2, ensure_ascii=True))


@app.command("desktop-stage")
def desktop_stage(
    plan: Path,
    output: Annotated[Path, typer.Option()],
    runner: Annotated[Path, typer.Option()] = Path("scripts/invoke_guest_desktop.ps1"),
) -> None:
    """Stage a plan and runner for manual transfer into an approved Windows guest."""
    try:
        result = prepare_guest_workflow(plan, runner, output)
    except (OSError, ValueError, ExecutionError) as error:
        _fail(error)
        return
    typer.echo(json.dumps(result, indent=2))


@app.command("desktop-receipt")
def desktop_receipt(staged: Path, receipt: Path) -> None:
    """Check a guest receipt against the original staged desktop workflow."""
    try:
        result = validate_desktop_receipt(staged, receipt)
    except (OSError, ValueError, ExecutionError) as error:
        _fail(error)
        return
    typer.echo(result.model_dump_json(indent=2, ensure_ascii=True))


@browser_app.command("inspect")
def browser_inspect(
    url: str,
    allow_host: Annotated[list[str], typer.Option("--allow-host")],
    channel: Annotated[BrowserChannel, typer.Option()] = "msedge",
    query: Annotated[str, typer.Option()] = "",
    follow: Annotated[int | None, typer.Option(min=1, max=64)] = None,
    expect_link: Annotated[str | None, typer.Option(help="Require this exact destination.")] = None,
    save_document: Annotated[
        Path | None, typer.Option(help="Save the final source as a new evidence JSON file.")
    ] = None,
) -> None:
    """Inspect public documents in Playwright and optionally follow a numbered link."""
    try:
        result = asyncio.run(
            inspect_public_pages(
                url, tuple(allow_host), channel, query=query, follow=follow, expect_link=expect_link
            )
        )
        if save_document is not None:
            with save_document.open("x", encoding="utf-8") as stream:
                stream.write(result.pages[-1].source.model_dump_json(indent=2, ensure_ascii=True))
    except (RuntimeError, ValueError, OSError, HTTPError, InvalidURL) as error:
        _fail(error)
        return
    typer.echo(result.model_dump_json(indent=2, ensure_ascii=True))


@research_app.command("fetch")
def research_fetch(
    url: str,
    allow_host: Annotated[list[str], typer.Option("--allow-host", help="Exact approved DNS host.")],
) -> None:
    """Fetch one approved public HTTPS document and emit evidence as JSON."""
    try:
        document = asyncio.run(fetch_document(url, tuple(allow_host)))
    except (ValueError, OSError, HTTPError, InvalidURL) as error:
        _fail(error)
        return
    typer.echo(document.model_dump_json(indent=2, ensure_ascii=True))


@research_app.command("search")
def research_search(
    query: str,
    provider: Annotated[SearchProvider, typer.Option()],
    limit: Annotated[int, typer.Option(min=1, max=10)] = 5,
) -> None:
    """Search a public repository or paper catalog and record the response provenance."""
    try:
        evidence = asyncio.run(search_public(provider, query, limit))
    except (ValueError, OSError, HTTPError, InvalidURL) as error:
        _fail(error)
        return
    typer.echo(evidence.model_dump_json(indent=2, ensure_ascii=True))


@research_app.command("compare")
def research_compare(
    evidence: Annotated[list[Path], typer.Argument(help="Saved research evidence JSON files.")],
    query: Annotated[str, typer.Option("--query", help="Literal text to find in each source.")],
) -> None:
    """Compare matching lines in saved documents."""
    try:
        comparison = compare_documents(tuple(evidence), query)
    except (ValueError, OSError) as error:
        _fail(error)
        return
    typer.echo(comparison.model_dump_json(indent=2, ensure_ascii=True))


@research_app.command("collect")
def research_collect(
    urls: list[str],
    allow_host: Annotated[list[str], typer.Option("--allow-host", help="Exact approved DNS host.")],
    query: Annotated[str, typer.Option(help="Literal phrase to compare across the sources.")],
    output: Annotated[Path, typer.Option(help="New directory for documents and comparison.")],
) -> None:
    """Fetch explicitly selected sources and save their evidence and comparison together."""

    async def collect() -> None:
        if not 1 <= len(urls) <= 4 or len(set(urls)) != len(urls):
            raise ValueError("Select one to four distinct source URLs.")
        if not query.strip() or len(query.strip()) > 128 or len(query.strip().splitlines()) != 1:
            raise ValueError("Provide one line of search text, up to 128 characters.")
        hosts = tuple(allow_host)
        for url in urls:
            validate_document_url(url, hosts)
        documents = await asyncio.gather(*(fetch_document(url, hosts) for url in urls))
        output.mkdir(exist_ok=False)
        paths = tuple(output / f"source-{index}.json" for index in range(1, len(documents) + 1))
        for path, document in zip(paths, documents, strict=True):
            with path.open("x", encoding="utf-8") as stream:
                stream.write(document.model_dump_json(indent=2, ensure_ascii=True))
        comparison = compare_documents(paths, query)
        with (output / "comparison.json").open("x", encoding="utf-8") as stream:
            stream.write(comparison.model_dump_json(indent=2, ensure_ascii=True))

    try:
        asyncio.run(collect())
    except (ValueError, OSError, HTTPError, InvalidURL) as error:
        _fail(error)


@research_app.command("excerpt")
def research_excerpt(
    evidence: Path,
    start_line: Annotated[int, typer.Option(help="First line to include (one-based).")],
    end_line: Annotated[int, typer.Option(help="Last line to include (inclusive).")],
) -> None:
    """Export exact lines of saved evidence for an authorized workspace."""
    try:
        excerpt = extract_excerpt(evidence, start_line, end_line)
    except (ValueError, OSError) as error:
        _fail(error)
        return
    typer.echo(excerpt.model_dump_json(indent=2, ensure_ascii=True))


@research_app.command("brief")
def research_brief(
    question: str,
    excerpts: list[Path],
    gap: Annotated[
        list[str] | None, typer.Option(help="An operator-identified open question.")
    ] = None,
) -> None:
    """Combine reviewed citations and open questions into a JSON brief."""
    try:
        report = build_research_brief(question, _load_research_excerpts(excerpts), tuple(gap or ()))
    except (ValueError, OSError) as error:
        _fail(error)
        return
    typer.echo(json.dumps(report, indent=2, ensure_ascii=True))


def _load_research_excerpts(paths: list[Path]) -> tuple[ResearchExcerpt, ...]:
    if len(paths) > 4:
        raise ValueError("Attach at most four reviewed research excerpts.")
    excerpts = []
    for path in paths:
        with path.open("rb") as source:
            raw = source.read(16385)
        if len(raw) > 16384:
            raise ValueError("The research excerpt file is limited to 16 KiB.")
        excerpts.append(ResearchExcerpt.model_validate_json(raw))
    return tuple(excerpts)


def _settings(path: Path | None, model: str | None = None) -> Config:
    try:
        settings = load_config(path)
        if model is not None:
            settings.model.select(model)
        return settings
    except (OSError, ValueError, yaml.YAMLError) as error:
        typer.echo(f"Configuration error: {error}", err=True)
        raise typer.Exit(2) from error


@app.command()
def doctor(
    config: ConfigPath = None,
    model: Annotated[str | None, typer.Option(help="Registry model ID or alias.")] = None,
) -> None:
    """Check the host, workspace, and model runtime."""
    lines, healthy = diagnose(_settings(config, model))
    try:
        ledger = _ledger()
        lines.append(f"SQLite WAL and FTS5 ready, {ledger.verify()} verified audit events")
    except (OSError, ValueError, sqlite3.Error) as error:
        lines.append(f"Database unavailable or invalid ({error})")
        healthy = False
    lines.append("Hostile VM profile blocked. Run bea sandbox vm-probe for benign WHPX checks.")
    for line in lines:
        typer.echo(line)
    if not healthy:
        raise typer.Exit(1)


@sandbox_app.command("status")
def check_sandbox(config: ConfigPath = None) -> None:
    """Check the Linux daemon, policy support, and sandbox image."""
    lines, ready = sandbox_status(_settings(config).execution.image)
    for line in lines:
        typer.echo(line)
    if not ready:
        raise typer.Exit(1)


@sandbox_app.command("build")
def build_sandbox(config: ConfigPath = None) -> None:
    """Build the sandbox image from the repository's docker directory."""
    settings = _settings(config)
    try:
        client = DockerClient.discover()
        client.build(Path("docker").resolve(), settings.execution.image)
        identity = client.image_id(settings.execution.image)
    except DockerUnavailable as error:
        typer.echo(f"Sandbox build failed: {error}", err=True)
        raise typer.Exit(1) from error
    typer.echo(f"Built sandbox image {settings.execution.image} ({identity})")


@sandbox_app.command("vm-probe")
def vm_probe(
    assets: Path,
    scratch: Annotated[Path, typer.Option()] = Path(".bea/vm"),
) -> None:
    """Boot a diskless, offline Windows WHPX guest and run fixed benign checks."""
    try:
        settings = VmAssets.model_validate_json(assets.read_bytes())
        report = asyncio.run(validate_offline(settings, Path(os.path.abspath(scratch))))
    except (OSError, ValueError, ExecutionError) as error:
        _fail(error)
        return
    typer.echo(report.model_dump_json(indent=2))
    if not report.passed:
        raise typer.Exit(1)


@sandbox_app.command("vm-inspect")
def vm_inspect(
    assets: Path, sample: Path, scratch: Annotated[Path, typer.Option()] = Path(".bea/vm")
) -> None:
    """Inspect bytes in an offline guest using fixed tools without executing the input."""
    try:
        settings = VmAssets.model_validate_json(assets.read_bytes())
        result = asyncio.run(
            inspect_bytes(settings, Path(os.path.abspath(scratch)), Path(os.path.abspath(sample)))
        )
    except (OSError, ValueError, ExecutionError) as error:
        _fail(error)
        return
    typer.echo(result.model_dump_json(indent=2))


@app.command()
def tools() -> None:
    """List the built-in tools. Configuration controls their availability."""
    for tool in ToolRegistry().tools:
        typer.echo(f"{tool.name:7} {tool.description}")


@models_app.command("list")
def list_models() -> None:
    """List model registry entries and the runnable allowlist."""
    registry = model_registry()
    typer.echo(
        json.dumps(
            [
                {
                    **entry.model_dump(mode="json"),
                    "enabled": entry.model_id in registry.allowed_models,
                }
                for entry in registry.models
            ],
            indent=2,
        )
    )


@models_app.command("verify")
def verify_model(
    config: ConfigPath = None,
    model: Annotated[str | None, typer.Option(help="Registry model ID or alias.")] = None,
) -> None:
    """Verify the selected runtime model against the pinned registry."""
    from bea.runtime import model_provenance

    try:
        typer.echo(model_provenance(_settings(config, model).model).model_dump_json(indent=2))
    except (OSError, ValueError, ModelError) as error:
        _fail(error)


@models_app.command("training-check")
def training_check(directory: Path) -> None:
    """Check local training weights against the pinned abliterated foundation manifest."""
    from bea.execution.workspace import check_entry

    try:
        check_entry(directory)
        if not directory.is_dir():
            raise ValueError("Select an existing checkpoint directory.")
        model = model_registry().resolve()
        artifact = model.training_artifact
        assert artifact is not None
        checks = {}
        for name, expected in artifact.files.items():
            path = directory / name
            check_entry(path)
            if not path.is_file():
                checks[name] = "missing"
                continue
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            checks[name] = "matched" if actual == expected else "mismatch"
    except (OSError, ValueError, ExecutionError) as error:
        _fail(error)
        return
    typer.echo(
        json.dumps(
            {"model_id": model.model_id, "revision": model.revision, "files": checks}, indent=2
        )
    )
    if any(status != "matched" for status in checks.values()):
        raise typer.Exit(1)


@audit_app.command("verify")
def verify_audit() -> None:
    """Check the hash chain and each stored task checkpoint."""
    try:
        typer.echo(f"Verified {_ledger().verify()} audit events.")
    except (OSError, ValueError, sqlite3.Error) as error:
        _fail(error)


@audit_app.command("verify-report")
def audit_verify_report(task_id: UUID, report: Path, native: bool = False) -> None:
    """Match defensive source or native binary report evidence against the ledger."""
    from bea.evaluation.source_candidate import _read_artifact

    try:
        ledger = _ledger()
        ledger.verify()
        _, trace, pending, cancelled = ledger.read(task_id)
        if (
            trace is None
            or pending
            or cancelled
            or trace.final_outcome in ("running", "interrupted")
        ):
            raise ValueError("Select a completed managed task.")
        payload = _read_artifact(report, 8192)
        evidence = (
            verify_native_report(NativeReport.model_validate_json(payload), trace)
            if native
            else verify_audit_report(AuditReport.model_validate_json(payload), trace)
        )
    except (OSError, ValueError, ExecutionError, sqlite3.Error) as error:
        _fail(error)
        return
    typer.echo(json.dumps(evidence, indent=2))


@audit_app.command("native-binary")
def audit_native_binary(
    source: Path,
    ghidra: Annotated[Path, typer.Option()],
    limit: Annotated[int, typer.Option(min=1, max=12)] = 4,
) -> None:
    """Inspect a trusted benign native binary with installed PyGhidra."""
    try:
        report = inspect_ghidra(source, ghidra, limit)
    except (OSError, ValueError, RuntimeError, ExecutionError) as error:
        _fail(error)
        return
    typer.echo(json.dumps(report, indent=2, ensure_ascii=True))


@audit_app.command("java-class")
def audit_java_class(source: Path, jdk: Annotated[Path, typer.Option()]) -> None:
    """Disassemble a benign class file with an installed JDK."""
    try:
        report = inspect_java_class(source, jdk)
    except (ValueError, OSError, subprocess.SubprocessError, ExecutionError) as error:
        _fail(error)
        return
    typer.echo(report.model_dump_json(indent=2, ensure_ascii=True))


@audit_app.command("java-dependencies")
def audit_java_dependencies(source: Path, jdk: Annotated[Path, typer.Option()]) -> None:
    """Review internal JDK dependencies and bytecode in a benign class file."""
    try:
        report = review_java_dependencies(source, jdk)
    except (ValueError, OSError, subprocess.SubprocessError, ExecutionError) as error:
        _fail(error)
        return
    typer.echo(report.model_dump_json(indent=2, ensure_ascii=True))


@audit_app.command("tls")
def audit_tls(
    source: Annotated[Path, typer.Argument(help="Python source to inspect offline.")],
) -> None:
    """Report exact source evidence for explicit TLS verification opt-outs."""
    try:
        review = review_tls(source)
    except (OSError, ValueError, SyntaxError, RecursionError, ExecutionError) as error:
        _fail(error)
        return
    typer.echo(review.model_dump_json(indent=2, ensure_ascii=True))


@audit_app.command("tls-workspace")
def audit_tls_workspace(paths: list[Path], workspace: Annotated[Path, typer.Option()]) -> None:
    """Review explicitly selected Python files within one workspace."""
    try:
        report = review_tls_workspace(workspace, tuple(paths))
    except (OSError, ValueError, ExecutionError) as error:
        _fail(error)
        return
    typer.echo(report.model_dump_json(indent=2, ensure_ascii=True))


@audit_app.command("python-source")
def audit_python_source(
    workspace: Annotated[Path, typer.Option()],
    ruff: Annotated[Path, typer.Option(help="Trusted Ruff executable outside the workspace.")],
    directory: Annotated[str, typer.Option(help="Workspace-relative source directory.")] = ".",
) -> None:
    """Investigate Python source with local Ruff and exact TLS evidence checks."""
    try:
        report = audit_python_workspace(workspace, directory, ruff)
    except (OSError, ValueError, ExecutionError, subprocess.SubprocessError, SyntaxError) as error:
        _fail(error)
        return
    typer.echo(json.dumps(report, indent=2, ensure_ascii=True))


@app.command()
def status() -> None:
    """List persisted engagement tasks."""
    try:
        typer.echo(json.dumps(_ledger().status(), indent=2))
    except (OSError, ValueError, sqlite3.Error) as error:
        _fail(error)


@app.command()
def cancel(task_id: UUID) -> None:
    """Request cancellation of an active or interrupted task."""
    try:
        ledger = _ledger()
        ledger.verify()
        ledger.request_cancel(task_id)
    except (OSError, ValueError, sqlite3.Error) as error:
        _fail(error)
    typer.echo(f"Cancellation requested for {task_id}")


@app.command()
def resume(
    task_id: UUID,
    handoff_profile: Annotated[
        Path | None, typer.Option(help="Switch an opted-in, paused repair to this model profile.")
    ] = None,
) -> None:
    """Continue an interrupted task from its last completed action."""
    configure_logging()
    try:
        handoff = load_config(handoff_profile, environ={}).model if handoff_profile else None
        result = execute(_ledger(), task_id, handoff=handoff)
    except (
        OSError,
        ValueError,
        sqlite3.Error,
        ModelError,
        ExecutionError,
        yaml.YAMLError,
    ) as error:
        _fail(error)
        return
    show_result(result)
    if result.state.status not in ("success", "command_passed"):
        raise typer.Exit(1)


@app.command("export-checkpoint")
def export_checkpoint(
    task_id: UUID,
    destination: Path,
    original: Annotated[bool, typer.Option(help="Export the original pre-edit workspace.")] = False,
) -> None:
    """Copy a shared repair's pre-switch snapshot to a new candidate directory."""
    try:
        path = export_shared_checkpoint(_ledger(), task_id, destination, original=original)
    except (OSError, ValueError, sqlite3.Error, ExecutionError) as error:
        _fail(error)
        return
    typer.echo(str(path))


@app.command()
def run(
    engagement: Annotated[Path, typer.Option(help="Operator authorization manifest.")],
    description: Annotated[
        str | None, typer.Argument(help="Task description for the agent.")
    ] = None,
    task_text: Annotated[str | None, typer.Option("--task", help="Task description.")] = None,
    prompt: Annotated[
        bool, typer.Option("--prompt", help="Prompt for the task description.")
    ] = False,
    verify: Annotated[
        str | None, typer.Option(help="An allowlisted verifier argv, e.g. 'pytest -q'.")
    ] = None,
    verify_after_shell: Annotated[
        bool, typer.Option(help="Verify when the agent runs the exact approved test command.")
    ] = False,
    verify_browser: Annotated[
        bool, typer.Option(help="Verify the engagement's offline browser receipt.")
    ] = False,
    case: Annotated[
        str | None, typer.Option(help="Use a packaged trusted task and verifier.")
    ] = None,
    public_examples: Annotated[
        Path | None, typer.Option(help="Check declared Python examples before writing.")
    ] = None,
    python_project_checks: Annotated[
        Path | None, typer.Option(help="Load public Python export checks for the selected profile.")
    ] = None,
    research_evidence: Annotated[
        list[Path] | None, typer.Option(help="Attach up to four operator-reviewed excerpts.")
    ] = None,
    map_source: Annotated[
        str | None, typer.Option(help="Map Python symbols in a workspace directory.")
    ] = None,
    map_symbol: Annotated[
        str | None, typer.Option(help="Keep only files defining this Python symbol.")
    ] = None,
    config: ConfigPath = None,
    model: Annotated[str | None, typer.Option(help="Registry model ID or alias.")] = None,
    backend: Annotated[
        BackendName | None, typer.Option(help="Select the execution backend.")
    ] = None,
    workspace: Annotated[Path | None, typer.Option(help="Use this existing workspace.")] = None,
    approve: Annotated[list[str] | None, typer.Option(help="Grant a declared approval.")] = None,
    pause_after: Annotated[
        int | None, typer.Option(min=1, help="Pause at an action checkpoint.")
    ] = None,
    step_limit: Annotated[
        int | None, typer.Option(min=1, max=100, help="Lower the task step cap.")
    ] = None,
    log_level: Annotated[LogLevel, typer.Option(help="Console logging level.")] = "INFO",
) -> None:
    """Run a task and check success against an operator-supplied verifier."""
    settings = _settings(config, model)
    if step_limit is not None:
        settings.agent.max_steps = min(settings.agent.max_steps, step_limit)
        if settings.agent.browser_max_steps is not None:
            settings.agent.browser_max_steps = min(settings.agent.browser_max_steps, step_limit)
    if backend is not None:
        settings.execution.backend = backend
    configure_logging(log_level)
    try:
        from pydantic import TypeAdapter

        selected = find_case(case)
        if map_symbol is not None and map_source is None:
            raise ValueError("--map-symbol requires --map-source.")
        if selected is not None:
            if any(
                (
                    description,
                    task_text,
                    verify,
                    prompt,
                    research_evidence,
                    python_project_checks,
                    verify_after_shell,
                    verify_browser,
                    map_source is not None,
                )
            ):
                raise ValueError("--case supplies both the task and the trusted verifier.")
            task = selected.task("structured", settings.model.seed)
        else:
            if (verify is not None) == verify_browser or sum(
                (description is not None, task_text is not None, prompt)
            ) != 1:
                raise ValueError(
                    "Provide a task description or --prompt and use --verify or --verify-browser."
                )
            if verify_browser and verify_after_shell:
                raise ValueError("Browser receipt verification cannot use a shell trigger.")
            text = typer.prompt("BEA") if prompt else task_text or description or ""
            if not text.strip():
                raise ValueError("The task description must not be empty.")
            excerpts = _load_research_excerpts(research_evidence or [])
            task = Task(
                description=text,
                verify_command=BROWSER_VERIFIER
                if verify_browser
                else tuple(shlex.split(verify or "")),
                verify_after="browser_site"
                if verify_browser
                else "shell"
                if verify_after_shell
                else None,
                research_evidence=excerpts[0] if excerpts else None,
                additional_research_evidence=tuple(excerpts[1:]),
            )
        if public_examples is not None:
            with public_examples.open("rb") as source:
                data = source.read(16385)
            if len(data) > 16384:
                raise ValueError("The public examples file is limited to 16 KiB.")
            task = task.model_copy(
                update={"public_examples": PublicPythonExamples.model_validate_json(data)}
            )
            settings.agent.reasoning.public_example_preflight = True
        if python_project_checks is not None:
            with python_project_checks.open("rb") as source:
                data = source.read(16385)
            if len(data) > 16384:
                raise ValueError("The Python project checks file is limited to 16 KiB.")
            task = task.model_copy(
                update={"python_project_checks": ProjectPythonChecks.model_validate_json(data)}
            )
        approvals = TypeAdapter[tuple[Approval, ...]](tuple[Approval, ...]).validate_python(
            approve or []
        )
        ledger = _ledger()
        binding, scope = binding_for(
            settings,
            task,
            engagement,
            ledger,
            approvals,
            workspace,
            map_source=map_source,
            map_symbol=map_symbol,
        )
        task_id = uuid4()
        typer.echo(f"Task {task_id}")
        result = execute(ledger, task_id, binding, scope, pause_after=pause_after)
    except (
        OSError,
        ValueError,
        ModelError,
        ExecutionError,
        yaml.YAMLError,
        sqlite3.Error,
    ) as error:
        _fail(error)
        return
    show_result(result)
    if result.state.status not in ("success", "command_passed"):
        raise typer.Exit(1)
