"""Execute an explicitly approved pure Python project as an isolated skill."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel, ConfigDict, JsonValue

from bea.core.config import ExecutionConfig
from bea.evaluation.project_candidate import ProjectManifest
from bea.evaluation.source_candidate import MAX_REVIEW_BYTES, _read_artifact
from bea.evaluation.source_release import approved_project_source
from bea.execution.docker import DockerExecutionBackend
from bea.verification.oracle import PROBE, CandidateReply


class SkillInput(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    args: tuple[JsonValue, ...] = ()
    kwargs: dict[str, JsonValue] = {}


async def invoke_project_skill(
    registry: Path, manifest_path: Path, input_path: Path
) -> dict[str, JsonValue]:
    raw = _read_artifact(manifest_path, MAX_REVIEW_BYTES)
    manifest = ProjectManifest.model_validate_json(raw)
    call = SkillInput.model_validate_json(_read_artifact(input_path, 4096))
    if manifest.interface:
        manifest.interface.check_call(call.args, call.kwargs)
    active, source, image_id = approved_project_source(registry, raw)
    names = manifest.editable + manifest.protected
    files = {names[0]: source.decode()} if len(names) == 1 else json.loads(source)
    if set(files) != set(names):
        raise ValueError("The approved skill does not match its declared files.")
    with TemporaryDirectory(prefix="bea-skill-", dir=registry.resolve().parent) as temp:
        root = Path(temp).resolve()
        workspace = root / "workspace"
        snapshot = root / "snapshot"
        workspace.mkdir()
        snapshot.mkdir()
        for name, code in files.items():
            (snapshot / name).write_bytes(code.encode())
        backend = DockerExecutionBackend(
            ExecutionConfig(workspace=workspace, command_timeout_seconds=15)
        )
        if backend.context.policy.image_id != image_id:
            raise ValueError("The Docker image differs from the verified skill runtime.")
        output = await backend.run_isolated_probe(
            snapshot,
            PROBE,
            json.dumps(
                {
                    "entry": manifest.entry,
                    "function": manifest.function,
                    "batches": [[(call.args, call.kwargs)]],
                }
            ),
        )
    meta = output.execution
    if (
        not output.success
        or output.exit_code != 0
        or output.stderr
        or meta is None
        or meta.executor != "container"
        or meta.network_enabled is not False
    ):
        raise ValueError("The isolated skill invocation failed.")
    batches = json.loads(output.stdout)
    if not isinstance(batches, list) or len(batches) != 1 or not isinstance(batches[0], str):
        raise ValueError("The skill returned an invalid response.")
    reply = CandidateReply.model_validate_json(batches[0])
    if reply.kind != "values" or reply.values is None or len(reply.values) != 1:
        raise ValueError("The skill could not produce one JSON result.")
    if manifest.interface and not manifest.interface.matches(
        reply.values[0], manifest.interface.returns
    ):
        raise ValueError("The skill result does not match the approved output interface.")
    return {"project": manifest.project, "revision": active.revision, "value": reply.values[0]}
