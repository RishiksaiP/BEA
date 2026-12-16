# BEA

**BEA (Beatrice Engine for Autonomy)** is a personal AI assistant that runs locally. I built it to keep chat, web research, and project work in one place. I can return to a saved conversation, look up a question and see the source passages, or ask BEA to work on a file and see which checks it ran.

![BEA running on Windows with a project tree, editor, and assistant pane](docs/assets/bea-desktop.png)

## Try it

With Python 3.12+ and [uv](https://docs.astral.sh/uv/getting-started/installation/), run these commands from the repository root. They work on CPU without model weights or an API key.

```sh
uv sync --locked
uv run --locked python scripts/run_demo.py --backend local --model mock
uv run --locked bea capability-plan "Calculate 41 + 3, then split the total into groups of 9."
```

In the first demo, a scripted model starts with the wrong diagnosis. A failing test prompts the controller to switch hypotheses, edit a disposable copy of the fixture, and rerun the test. Expect four actions and `COMMAND_PASSED`. The second demo verifies two dependent operations and returns four complete groups with eight left over. It records the run in SQLite.

For live inference and the Electron app, follow the [local model and desktop setup](docs/reproduction.md#optional-live-model).

## How it works

```mermaid
flowchart LR
    A[Desktop or CLI] --> B[Task and allowed tools]
    B --> C[Model proposes a typed action]
    C --> D[Controller checks and runs it]
    D --> E[Verifier checks the result]
    E -->|More work needed| C
    E --> F[Result and SQLite audit]
```

- **Tool calling.** Pydantic validates action arguments before dispatch. The controller enforces tool and workspace permissions, records observations, and caps the run. [Action schema](src/bea/core/actions.py) · [Controller](src/bea/core/agent.py)
- **Research and recall.** SQLite FTS5/BM25 ranks saved source passages. Evidence carries source IDs and character offsets, so the verifier can check the quote against the saved text. [Retrieval](src/bea/managed/evidence_search.py) · [Tests](tests/integration/test_specialist_evidence.py)
- **Workspace and SQL.** The workspace uses React and TypeScript on Electron. SQLite stores workspace state and run events. [Desktop store](apps/desktop/src/main/store.ts) · [Python ledger](src/bea/managed/ledger.py)
- **Evaluation.** Passing a public command and passing sealed replay have separate verdicts. The harness reruns candidates with held-out checks and retains failed attempts. [Comparison runner](scripts/compare_local_models.py) · [Replay verifier](src/bea/verification/oracle.py)

## What I learned from running it

- A patch that passed public tests still failed on negative input in sealed replay. Batching reads and reserving the last action for verification moved one repair fixture from **0/2 to 2/2**. A different eight-action task failed across all four approaches. [Engineering trials](docs/research-report.md#engineering-reliability)
- A CPU router beat the 8B reference **18/24 to 17/24** on the first cohort and lost **21/30 to 22/30** on fresh tasks. Its median decision time was **0.037 ms**. I kept it experimental. [Routing results](docs/research-report.md#retrieval-and-lightweight-routing)
- Grouped-query attention matched the dense reference in **48/48** numerical checks. At 256 positions with two shared KV heads, stored K/V values used **64 KiB** against **256 KiB** in the expanded reference. [Attention code and rerun instructions](docs/reproduction.md#numerical-and-ml-code-samples)

[Technical report](docs/research-report.md) · [Reproduction and tests](docs/reproduction.md) · [Architecture](docs/architecture.md)

Rishik Panjugala led the design, integration, and evaluation with AI assistance. The project uses upstream models, runtimes, and published algorithms. [Attribution](docs/attribution.md) · [Citation](CITATION.cff) · [MIT license](LICENSE)
