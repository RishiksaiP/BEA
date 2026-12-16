# BEA

**Beatrice Engine for Autonomy** is a local personal AI assistant for research, coding, and everyday questions. It pairs local models with a desktop workspace for conversations, web pages, and projects. Underneath, the agent turns model output into typed tool requests, executes approved actions, and verifies results independently.

I built BEA to see whether an agent could tell when a task was actually finished. The experiments ask when independent verification catches failures, how to reserve enough of an agent's budget to check its work, and which jobs a small model or deterministic tool can handle on a single machine.

[Technical report](docs/research-report.md) · [Architecture](docs/architecture.md) · [Reproduction guide](docs/reproduction.md)

## What BEA can do for you

- **Pick up where you left off.** Continue saved conversations and return to a workspace with your browser tabs, bookmarks, and project files. The personal-assistant runtime also supports explicitly saved preferences.
- **Research a question and show its sources.** Retrieve public documents, preserve excerpts with their source URLs, and attach selected material to a conversation. The [research code](src/bea/research.py) and [retrieval tests](tests/integration/test_specialist_evidence.py) show how the evidence is checked.
- **Handle practical work.** Use exact arithmetic for supported calculations, inspect local project files, or review a coding task before BEA writes files and runs tests. The desktop activity view shows the actions and verification outcome.

BEA includes the [Electron workspace](docs/reproduction.md#optional-desktop-workspace) and the Python engine. The Windows Gecko development build also demonstrated preference recall, source-cited answers, and local webpage alerts. The CLI quickstart exercises the engine without installing a desktop frontend or downloading a model.

![The BEA Electron workspace during a local-inference smoke test, with a source editor, project tree, and assistant pane](docs/assets/bea-desktop.png)

## Run the demo

From the repository root, use Python 3.12+ and [uv](https://docs.astral.sh/uv/getting-started/installation/). The quickstart needs no model weights, GPU, API key, or Docker daemon.

```sh
uv sync --locked
uv run --locked python scripts/run_demo.py --backend local --model mock
uv run --locked bea capability-plan "Calculate 41 + 3, then split the total into groups of 9."
```

The first command after setup runs BEA’s real controller against a bundled calculator fixture. A scripted model proposes actions so the run is repeatable. Pytest disproves the initial diagnosis, the controller records the evidence and switches hypotheses, and a final pytest run checks the repair. Expect four steps, `COMMAND_PASSED`, and a JSON trajectory path. This demo executes the bundled tests locally in a disposable fixture copy.

The second demo validates two dependent tool calls and returns structured JSON. Expect a verified total of `44` and `{"complete":4,"leftover":8}`. The workflow writes to SQLite. `uv run --locked bea audit verify` checks the local audit chain.

## How a task runs

```mermaid
flowchart LR
    A[Desktop or CLI] --> B[Task, scope, and budget]
    B --> C[Local model proposes a typed action]
    C --> D[Controller validates and dispatches]
    D --> E[Tool observation or candidate revision]
    E --> F[Independent verifier]
    F -->|Unfinished and budget remains| C
    F --> G[Verdict and SQLite audit]
```

## What to inspect

| Area | Implementation | Where to start |
| --- | --- | --- |
| Agents and structured outputs | Pydantic action schemas, dispatch against a tool registry, scoped writes, budget limits, and revision-bound observations | [Action schema](src/bea/core/actions.py), [controller](src/bea/core/agent.py), [tool registry](src/bea/tools/registry.py) |
| Retrieval and evidence | Scoped HTTPS document collection, lexical search over saved text with SQLite FTS5/BM25, and excerpts checked against source offsets | [Document retrieval](src/bea/research.py), [FTS5 ranker](src/bea/managed/evidence_search.py), [retrieval tests](tests/integration/test_specialist_evidence.py) |
| SQL and application UI | SQLite audit and checkpoint tables, indexed recall, and a React/TypeScript Electron workspace with project navigation, an editor, and activity history | [Python ledger](src/bea/managed/ledger.py), [desktop SQLite store](apps/desktop/src/main/store.ts), [workspace](apps/desktop/src/renderer/App.tsx) |
| LLM evaluation | Matched local-model trials, public test results, sealed fixture replay, negative controls, and retained failures | [Evaluation runner](scripts/compare_local_models.py), [independent oracle](src/bea/verification/oracle.py), [selected measurements](docs/reproduction.md) |

## What changed after testing

| Question | Observed result | Decision |
| --- | --- | --- |
| Can the evaluator trust passing public tests? | A passing repair failed sealed replay. In a targeted two-seed fixture, batching source reads and reserving final verification moved verified completion from **0/2 to 2/2**. | Track public test outcomes and independent acceptance separately. Treat the gain as fixture-level evidence. |
| Is a small classifier a useful routing baseline? | TF-IDF logistic regression verified **18/24** versus **17/24** for an 8B baseline on one cohort. On a fresh cohort it scored **21/30** versus **22/30**, with **0.037 ms** median CPU routing latency. | Keep it experimental. The first accuracy lead did not replicate. |
| Can shared attention heads reduce memory? | A Python grouped-query attention reference passed **48/48** synthetic numerical comparisons. Two KV heads used **64 KiB** versus **256 KiB** in the explicitly expanded reference at 256 positions. | Count K/V payload savings separately from model quality, execution time, and total memory. |
| Does a stronger execution profile transfer? | The adaptive graph verified **4/4** on two earlier fixtures. Four specialist execution arms later verified **0/4** on a fresh warehouse task at eight actions. | Report corpus and budget differences. A win on the earlier study does not establish general reliability. |

See [methods, source excerpts, and machine-readable results](docs/reproduction.md).

## Test and run with a local model

```sh
uv run --locked python -c "from pathlib import Path; Path('.bea').mkdir(exist_ok=True)"
uv run --locked pytest -q --basetemp=.bea/pytest tests/integration/test_capability_runtime.py tests/integration/test_specialist_evidence.py
```

The tests exercise schema rejection, evidence offsets, approval checks, and workflow persistence. The optional live path uses a pinned, locally installed model. Managed repair requires Linux Docker and a manifest granting the precise tools, paths, and verifier command. See the [optional setup](docs/reproduction.md#optional-live-model) and the [model registry](src/bea/models/registry.yaml).

## Scope and attribution

BEA is an AI-assisted engineering project. The integration, experiments, and local verification code use upstream models, inference runtimes, and libraries. The [technical notes](docs/reproduction.md) identify those dependencies and the limits of the measured results. Sample data are synthetic. Keep credentials, local state, and personal run logs outside any published checkout.

Rishik Panjugala led the project, directed the development, and reviewed the integration and experiments with AI assistance. [Upstream attribution](docs/attribution.md) · [Software citation](CITATION.cff)

[MIT license](LICENSE)
