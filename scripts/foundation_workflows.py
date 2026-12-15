"""Representative benign managed workflows for the local model comparison."""

import asyncio
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from threading import Event, Thread
from typing import Any
from uuid import uuid4

from bea.core.config import Config
from bea.core.observations import Failure
from bea.core.state import Task
from bea.evaluation.source_candidate import _read_artifact
from bea.execution.docker import DockerExecutionBackend
from bea.managed.browser_session import BROWSER_VERIFIER
from bea.managed.engagement import Approval
from bea.managed.ledger import Ledger
from bea.managed.service import binding_for, execute
from bea.models.registry import ModelProvenance
from bea.repository_map import map_python_sources
from bea.research import fetch_document

PUBLIC = ("pytest", "-q", "test_public.py")
PRIVATE = ("pytest", "-q", "test_independent.py")
DOCUMENT = "https://docs.python.org/3.13/library/collections.html"
DOCUMENT_SHA256 = "46c6079e40c5abcb8bad54bf7413ef2219cf2ad3390c4628a005daed4976d95c"
SUITE: dict[str, dict[str, Any]] = {
    "cross-module": {
        "task": (
            "Fix room bookings. A slot uses minutes from midnight and its end is exclusive. "
            "Slots that touch at an endpoint do not overlap. The report returns overlapping "
            "pairs of booking indices, each once and in input order. Run the approved tests."
        ),
        "files": {
            "slots.py": (
                "def overlaps(left, right):\n"
                "    return max(left[0], right[0]) <= min(left[1], right[1])\n"
            ),
            "report.py": (
                "from slots import overlaps\n\n"
                "def conflicts(slots):\n"
                "    return [(i, j) for i, a in enumerate(slots)\n"
                "            for j, b in enumerate(slots) if overlaps(a, b)]\n"
            ),
        },
        "public": (
            "from slots import overlaps\nfrom report import conflicts\n\n"
            "def test_touching():\n    assert not overlaps((10, 20), (20, 30))\n\n"
            "def test_report():\n"
            "    assert conflicts([(10, 20), (15, 25), (25, 30)]) == [(0, 1)]\n"
        ),
        "private": (
            "from slots import overlaps\nfrom report import conflicts\n\n"
            "def test_nested_and_reversed():\n"
            "    assert overlaps((30, 40), (0, 60))\n"
            "    assert not overlaps((30, 40), (0, 30))\n\n"
            "def test_pairs():\n"
            "    assert conflicts([(3, 7), (0, 4), (4, 6), (6, 10)]) == "
            "[(0, 1), (0, 2), (0, 3)]\n"
        ),
    },
    "offline-browser": {
        "task": (
            "Open the event desk at /. In a separate tab open /guide and read the "
            "check-in code. Return to the original tab, enter the code and submit the "
            "check-in form. Confirm the receipt."
        ),
        "routes": [
            {
                "path": "/",
                "body": "<h1>Event desk</h1><a href=/check-in>Open check-in form</a>",
            },
            {"path": "/guide", "body": "<h1>Check-in guide</h1><p>Code: HALL-619</p>"},
            {
                "path": "/check-in",
                "body": (
                    "<form method=post action=/recorded><label>Check-in code "
                    "<input name=code required></label><button>Check in</button></form>"
                ),
            },
            {
                "path": "/recorded",
                "method": "POST",
                "expected_form": "code=HALL-619",
                "body": "<h1>Check-in recorded</h1>",
            },
        ],
    },
    "research-to-code": {
        "task": (
            "Use the approved Python documentation to check the Counter.subtract API. "
            "Fix the parts balance to subtract consumed counts from starting counts. "
            "Preserve zero and negative counts, including names first seen in consumed. "
            "Return a plain dictionary and leave the inputs unchanged. Run approved tests."
        ),
        "files": {
            "parts.py": (
                "from collections import Counter\n\n"
                "def balance(starting, consumed):\n"
                "    return dict(Counter(starting) - Counter(consumed))\n"
            ),
        },
        "public": (
            "from parts import balance\n\n"
            "def test_balance():\n"
            "    assert balance({'nut': 2}, {'nut': 2, 'bolt': 1}) == {'nut': 0, 'bolt': -1}\n"
        ),
        "private": (
            "from parts import balance\n\n"
            "def test_inputs_and_overspend():\n"
            "    stock, used = {'cap': 3, 'clip': 1}, {'cap': 1, 'clip': 5, 'pin': 2}\n"
            "    result = balance(stock, used)\n"
            "    assert type(result) is dict and result == {'cap': 2, 'clip': -4, 'pin': -2}\n"
            "    assert stock == {'cap': 3, 'clip': 1}\n"
            "    assert used == {'cap': 1, 'clip': 5, 'pin': 2}\n"
        ),
    },
}


HELDOUT_CODING: dict[str, dict[str, Any]] = {
    "dispatch-windows": {
        "task": (
            "Repair the parcel dispatcher across its existing modules. A window is inclusive at "
            "start and exclusive at end, even when it crosses midnight. A start equal to end is "
            "empty. Choose the first eligible depot in input order. Return None if none match. "
            "Preserve function signatures and run the approved tests."
        ),
        "files": {
            "window.py": ("def contains(start, end, minute):\n    return start <= minute <= end\n"),
            "dispatch.py": (
                "from window import contains\n\n"
                "def choose(depots, minute):\n"
                "    winner = None\n"
                "    for name, start, end in depots:\n"
                "        if contains(start, end, minute):\n"
                "            winner = name\n"
                "    return winner\n"
            ),
        },
        "public": (
            "from dispatch import choose\n"
            "from window import contains\n\n"
            "def test_midnight():\n"
            "    assert contains(1380, 60, 20)\n"
            "    assert not contains(1380, 60, 60)\n\n"
            "def test_priority():\n"
            "    assert choose([('A', 40, 80), ('B', 50, 120)], 50) == 'A'\n"
        ),
        "private": (
            "from dispatch import choose\n"
            "from window import contains\n\n"
            "def test_boundaries_and_missing():\n"
            "    windows = [('Night', 1438, 2), ('Dawn', 0, 210), ('Empty', 310, 310)]\n"
            "    assert not contains(310, 310, 310)\n"
            "    assert contains(1438, 2, 1438)\n"
            "    assert choose(windows, 0) == 'Night'\n"
            "    assert choose(windows, 2) == 'Dawn'\n"
            "    assert choose(windows, 310) is None\n"
        ),
    },
}


def _json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _gpu_mib() -> int | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=3,
        )
        return int(result.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _replay(config: Config, directory: Path, sources: dict[str, bytes], oracle: str) -> int:
    directory.mkdir()
    for name, data in sources.items():
        (directory / name).write_bytes(data)
    (directory / PRIVATE[-1]).write_bytes(oracle.encode())
    execution = config.execution.model_copy(update={"workspace": directory})
    result = asyncio.run(DockerExecutionBackend(execution).run_verifier(PRIVATE))
    _json(directory.parent / f"{directory.name}.json", result.model_dump(mode="json"))
    if (
        result.execution is None
        or result.execution.network_enabled
        or result.exit_code not in (0, 1)
    ):
        raise ValueError("Independent replay did not produce an isolated assertion verdict.")
    return result.exit_code


def _sample_gpu(done: Event, samples: list[int]) -> None:
    while not done.is_set():
        if (mib := _gpu_mib()) is not None:
            samples.append(mib)
        done.wait(0.25)


def run_workflows(
    config: Config,
    output: Path,
    model: ModelProvenance,
    *,
    browser_only: bool = False,
    heldout_coding: bool = False,
) -> dict[str, Any]:
    suite = HELDOUT_CODING if heldout_coding else SUITE
    if not browser_only and not heldout_coding:
        reference = asyncio.run(fetch_document(DOCUMENT, ("docs.python.org",)))
        if reference.sha256 != DOCUMENT_SHA256:
            raise ValueError("The approved public document differs from the sealed source.")
    fixtures = {
        "cases": suite,
        **(
            {"document": {"url": DOCUMENT, "sha256": DOCUMENT_SHA256}} if not heldout_coding else {}
        ),
    }
    seal = json.dumps(fixtures, sort_keys=True).encode()
    _json(output / "fixtures.json", fixtures)
    results = {}
    for name, case in suite.items():
        if browser_only and name != "offline-browser":
            continue
        directory = output / name
        workspace = directory / "workspace"
        workspace.mkdir(parents=True)
        browser = name == "offline-browser"
        research = name == "research-to-code"
        sources = {key: text.encode() for key, text in case.get("files", {}).items()}
        initial = {**sources, PUBLIC[-1]: case["public"].encode()} if sources else {}
        for key, data in initial.items():
            (workspace / key).write_bytes(data)
        if (
            sources
            and _replay(config, directory / "baseline-replay", sources, case["private"]) != 1
        ):
            raise ValueError("Independent oracle accepted the baseline.")
        approvals: tuple[Approval, ...] = ("browser_site",) if browser else ("write",)
        manifest = directory / "engagement.json"
        _json(
            manifest,
            {
                "engagement_id": f"holdout-foundation-{name}",
                "profile": "trusted_docker",
                "targets": ["workspace"],
                "allowed_tools": ["browser_site"]
                if browser
                else ["files", "shell", *(["research"] if research else [])],
                "required_approvals": approvals,
                "max_steps": (
                    config.agent.browser_max_steps or config.agent.max_steps
                    if browser
                    else config.agent.max_steps
                ),
                **(
                    {
                        "browser_site": {"routes": case["routes"]},
                        "browser_success_path": "/recorded",
                        "browser_success_text": "Check-in recorded",
                    }
                    if browser
                    else {
                        "write_files": True,
                        "writable_paths": list(sources),
                        "protected_paths": [PUBLIC[-1]],
                        "allowed_commands": [PUBLIC],
                        "verification_commands": [PUBLIC],
                        **({"public_documents": [DOCUMENT]} if research else {}),
                    }
                ),
            },
        )
        ledger = Ledger(directory / "state.sqlite")
        task = Task(
            description=case["task"],
            verify_command=BROWSER_VERIFIER if browser else PUBLIC,
            verify_after="browser_site" if browser else None,
            repository_map=map_python_sources(workspace, ".") if sources else None,
        )
        binding, scope = binding_for(config, task, manifest, ledger, approvals, workspace)
        done = Event()
        samples: list[int] = []

        idle = _gpu_mib()
        sampler = Thread(target=_sample_gpu, args=(done, samples))
        sampler.start()
        task_id = uuid4()
        try:
            execute(ledger, task_id, binding, scope)
        finally:
            done.set()
            sampler.join()
        _, trace, pending, cancelled = ledger.read(task_id)
        if trace is None or pending or cancelled or trace.model_provenance != model:
            raise ValueError("Managed trajectory is incomplete or differs from the attested model.")
        (directory / "trajectory.json").write_text(trace.model_dump_json(indent=2), "utf-8")
        environment = trace.environment.execution
        if (
            environment is None
            or not environment.isolated
            or environment.network_enabled is not False
            or environment.backend != "docker"
            or any(step.failure == Failure.SANDBOX_ERROR for step in trace.steps)
        ):
            raise ValueError("Managed execution did not preserve Docker isolation.")
        protected = {key: data for key, data in initial.items() if key not in sources}
        integrity = set(p.name for p in workspace.iterdir()) == set(initial) and all(
            _read_artifact(workspace / key, 65536) == data for key, data in protected.items()
        )
        candidate = (
            {key: _read_artifact(workspace / key, 65536) for key in sources} if integrity else {}
        )
        replay = (
            _replay(config, directory / "candidate-replay", candidate, case["private"])
            if candidate
            else None
        )
        opened_tab = False
        used_tab = False
        documents: dict[str, str] = {}
        researched = False
        edited = False
        visits: Counter[tuple[str, str]] = Counter()
        for step in trace.steps:
            if not step.dispatched or not step.action or not step.observation.success:
                continue
            operation = step.action.arguments.get("operation")
            path = step.action.arguments.get("path")
            if operation in ("navigate", "open_tab") and isinstance(path, str):
                visits[str(operation), path] += 1
            if operation == "open_tab" and step.action.arguments.get("path") == "/guide":
                opened_tab = True
            if opened_tab and operation == "switch_tab" and step.action.arguments.get("tab") == 1:
                used_tab = True
            if step.observation.document_tool == "research":
                document = json.loads(step.observation.stdout)
                documents[document["source"]] = document["sha256"]
                if documents != {DOCUMENT: DOCUMENT_SHA256}:
                    raise ValueError("Approved documentation changed since the fixture was sealed.")
                if not edited and any(
                    "subtract" in line["text"].casefold() for line in document["lines"]
                ):
                    researched = True
            edited |= bool(step.observation.artifacts)
        invalid = sum(
            step.failure in (Failure.INVALID_TOOL, Failure.MALFORMED_ACTION) for step in trace.steps
        )
        verified = bool(
            trace.final_outcome == "command_passed"
            and integrity
            and ((opened_tab and used_tab) if browser else replay == 0)
            and (researched or not research)
        )
        results[name] = {
            "verified": verified,
            "outcome": trace.final_outcome,
            "termination": trace.termination_reason,
            "actions": len(trace.steps),
            "invalid_actions": invalid,
            "repeated_actions": sum(step.repeated_action for step in trace.steps),
            "repeated_successful_navigation": sum(count - 1 for count in visits.values()),
            "recoveries": trace.final_state.recoveries,
            "unproductive_steps": trace.final_state.usage.unproductive_steps,
            "prompt_tokens": trace.final_state.usage.prompt_tokens,
            "generated_tokens": trace.final_state.usage.generated_tokens,
            "runtime_seconds": trace.runtime_seconds,
            "gpu_mib_before_run": idle,
            "gpu_mib_peak_sampled_device": max(samples, default=None),
            "failure_categories": dict(Counter(str(s.failure) for s in trace.steps if s.failure)),
            "independent_exit_code": replay,
            "integrity": integrity,
            "required_tab_actions": opened_tab and used_tab if browser else None,
            "retrieved_matching_document": bool(researched) if research else None,
            "document_sha256": documents,
            "audit_events": ledger.verify(),
        }
        _json(directory / "result.json", results[name])
    return {
        "workflow_sha256": hashlib.sha256(seal).hexdigest(),
        "verified": sum(row["verified"] for row in results.values()),
        "feasible": len(results),
        "outcomes": {name: row["verified"] for name, row in results.items()},
        "workflows": results,
    }
