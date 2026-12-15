# BEA

**Beatrice Engine for Autonomy** is a local agent runtime that turns model output into typed tool requests, executes approved actions, and verifies the result independently of the model. The project includes a Python CLI, a React/TypeScript desktop workspace, SQLite-backed run history, and an evaluation harness for comparing agent behavior on fixed tasks.

## Run the demo

From the repository root, use Python 3.12+ and [uv](https://docs.astral.sh/uv/getting-started/installation/). The quickstart needs no model weights, GPU, API key, or Docker daemon.

```sh
uv sync --locked
uv run --locked python scripts/run_demo.py --backend local --model mock
uv run --locked bea capability-plan "Calculate 41 + 3, then split the total into groups of 9."
```

The first command after setup runs BEA’s real controller against a bundled calculator fixture. A scripted model proposes actions so the run is repeatable. Pytest disproves the initial diagnosis, the controller records the evidence and switches hypotheses, and a final pytest run checks the repair. Expect four steps, `COMMAND_PASSED`, and a JSON trajectory path. This demo executes the bundled tests locally in a disposable fixture copy.

The second demo validates two dependent tool calls and returns structured JSON. Expect a verified total of `44` and `{"complete":4,"leftover":8}`. The workflow writes to SQLite. `uv run --locked bea audit verify` checks the local audit chain.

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

See [methods, source excerpts, and machine-readable results](docs/reproduction.md).

## Test and run with a local model

```sh
uv run --locked python -c "from pathlib import Path; Path('.bea').mkdir(exist_ok=True)"
uv run --locked pytest -q --basetemp=.bea/pytest tests/integration/test_capability_runtime.py tests/integration/test_specialist_evidence.py
```

The tests exercise schema rejection, evidence offsets, approval checks, and workflow persistence. The optional live path uses a pinned, locally installed model. Managed repair requires Linux Docker and a manifest granting the precise tools, paths, and verifier command. See the [optional setup](docs/reproduction.md#optional-live-model) and the [model registry](src/bea/models/registry.yaml).

## Scope and attribution

BEA is an AI-assisted engineering project. The integration, experiments, and local verification code use upstream models, inference runtimes, and libraries. The [technical notes](docs/reproduction.md) identify those dependencies and the limits of the measured results. Sample data are synthetic. Keep credentials, local state, and personal run logs outside any published checkout.

[MIT license](LICENSE)
