"""Small, advisory rankings for the next available tool operations."""

from pathlib import PurePosixPath

from bea.core.actions import Action
from bea.core.observations import Failure, Observation
from bea.core.state import ActionScore, AgentState, SkillLookup, UsefulObservation


def remember(state: AgentState, action: Action, observation: Observation) -> None:
    operation = action.arguments.get("operation")
    path = action.arguments.get("path")
    is_file = action.tool == "files"
    if is_file and operation == "read" and isinstance(path, str):
        if path in state.failed_reads:
            state.failed_reads.remove(path)
        if observation.failure == Failure.TOOL_ERROR:
            state.failed_reads = [*state.failed_reads[-3:], path]
    if not observation.success:
        return
    if is_file and operation == "read_many":
        for source in observation.sources:
            remember(
                state,
                action.model_copy(update={"arguments": {"operation": "read", "path": source.path}}),
                Observation(success=True, stdout=source.text, source=source),
            )
        return
    output = observation.stdout or observation.stderr
    query = action.arguments.get("query")
    if action.tool == "memory" and isinstance(query, str) and query.startswith("skill:"):
        state.skill_lookup = SkillLookup(query=query, result=output[:1000])
    if is_file and operation == "list":
        directory = PurePosixPath(
            path.replace("\\", "/") if isinstance(path, str) else "."
        ).as_posix()
        state.directory_observations.pop(directory, None)
        state.directory_observations[directory] = output[:1200]
        if len(state.directory_observations) > 4:
            del state.directory_observations[next(iter(state.directory_observations))]
    if is_file and operation in ("write", "write_json"):
        text = action.arguments.get("text")
        if isinstance(text, str) and observation.artifacts:
            path = observation.artifacts[0].path
            output = text
        elif observation.artifacts:
            path = observation.artifacts[0].path
    if not output and not (is_file and operation == "read"):
        return
    evidence = UsefulObservation(
        tool=action.tool,
        operation=operation if isinstance(operation, str) else None,
        path=path if isinstance(path, str) else None,
        output=output[:1800],
    )
    state.latest_useful_observation = evidence
    if is_file and operation in ("read", "write", "write_json"):
        state.file_evidence = evidence
        if evidence.path is not None and (
            state.task.verify_artifact is not None or state.task.verify_after == "shell"
        ):
            state.recent_files.pop(evidence.path, None)
            state.recent_files[evidence.path] = evidence.model_copy(update={"output": output[:700]})
            if len(state.recent_files) > 4:
                del state.recent_files[next(iter(state.recent_files))]


def rank_actions(state: AgentState, available: tuple[str, ...]) -> tuple[ActionScore, ...]:
    inspected = state.file_evidence is not None
    active = state.hypothesis(state.active_hypothesis) if state.active_hypothesis else None
    supported = active is not None and active.status == "supported"
    failing = state.verification is not None and not state.verification.passed
    scores: list[ActionScore] = []

    def add(operation: str, progress: int, information: int, relevance: int, risk: int) -> None:
        scores.append(
            ActionScore(
                operation=operation,
                expected_progress=progress,
                information_gain=information,
                relevance=relevance,
                cost=1,
                risk=risk,
            )
        )

    if "files" in available:
        add("files.read", 1, 2 if inspected else 4, 2, 0)
        add("files.list", 1, 2, 1, 0)
        add("files.search", 1, 1, 1, 0)
        add("files.write", 4 if inspected else 0, int(failing), 3 if supported else 2, 1)
    for tool in available:
        if tool != "files":
            add(tool, 1, 1, 1, 1)
    return tuple(sorted(scores, key=lambda score: score.total, reverse=True))
