# BEA

BEA (Beatrice Engine for Autonomy) is a local AI assistant for chat, cited research, and scoped project work.

[![CI](https://img.shields.io/github/actions/workflow/status/RishiksaiP/BEA/ci.yml?branch=main&label=CI)](https://github.com/RishiksaiP/BEA/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![TypeScript and Electron](https://img.shields.io/badge/Desktop-TypeScript%20%2B%20Electron-3178C6?logo=electron&logoColor=white)](apps/desktop/package.json)
[![MIT License](https://img.shields.io/badge/License-MIT-2E8555)](LICENSE)

![BEA on Windows with a project tree, editor, and assistant pane](docs/assets/bea-desktop.png)

## Quickstart

Use Python 3.12+ and [uv](https://docs.astral.sh/uv/getting-started/installation/). After installing dependencies, both demos run offline on CPU without model weights, an API key, or Docker.

```sh
uv sync --locked
uv run --locked python scripts/run_demo.py --backend local --model mock
uv run --locked bea capability-plan "Calculate 41 + 3, then split the total into groups of 9."
```

The first demo uses a scripted model and a disposable copy of a calculator fixture. A failed test changes the controller's diagnosis. The final test checks the repair.

```text
Step 1 · H1 · shell ["pytest", "-q"] · exit 1 · local/host · 265 ms · wrong_hypothesis
Step 2 · H2 · files · local/controller · 0 ms · ok
Step 3 · H2 · files · local/controller · 1 ms · ok
Step 4 · H2 · shell ["pytest", "-q"] · exit 0 · local/host · 233 ms · ok
COMMAND_PASSED · operator command passed
Operator verifier exited with code 0.
```

The plan command emits JSON with two verified results. The total is `{"numerator":44,"denominator":1}` and the partition is `{"complete":4,"leftover":8}`. The results and audit events are stored in SQLite.

## Architecture

```mermaid
flowchart LR
    Desktop["Electron desktop · React / TypeScript"] -->|IPC + Python bridge| Controller["Python controller<br/>Pydantic actions · scope checks · budgets"]
    CLI[CLI] --> Controller
    Controller <-->|Prompts and typed actions| Model[Local model inference]
    Controller -.-> Router[Experimental CPU router]
    Controller <-->|Evidence and run state| Storage[SQLite · FTS5 / BM25 · audit ledger]
    Controller --> Execution[Scoped tools · managed Docker execution]
    Execution -->|Candidate workspace| Verifier[Independent sealed replay]
    Verifier -->|Verdict| Controller
```

- **Tool calling.** Pydantic validates arguments before dispatch. The controller checks allowed tools and workspace access, then bounds actions and retries. [Action schema](src/bea/core/actions.py) · [Controller](src/bea/core/agent.py)
- **Research and recall.** An FTS5/BM25 ranker searches saved source passages. Each quote is checked against its source ID and character offsets. [Evidence ranker](src/bea/managed/evidence_search.py) · [Retrieval tests](tests/integration/test_specialist_evidence.py)
- **Desktop and state ledger.** The workspace shares project, browser, and chat state through typed IPC. The Python ledger stores run checkpoints and hash-linked audit events. [Desktop store](apps/desktop/src/main/store.ts) · [Run ledger](src/bea/managed/ledger.py)
- **Sealed evaluation.** A public command pass and an independent replay pass have separate verdicts. The oracle verifies held-out cases and protected file integrity in a fresh workspace. [Replay oracle](src/bea/verification/oracle.py) · [Comparison runner](scripts/compare_local_models.py)

## Benchmarks

| Study | Result | Scope |
| --- | --- | --- |
| Sealed repair replay | **0/2 → 2/2** after batching source reads and reserving a verification action. | Two seeds on one fixture. Four approaches still failed on a different eight-action task. [Setup and results](docs/reproduction.md#sealed-replay-repair) |
| CPU routing | **18/24 vs. 17/24** initially, **21/30 vs. 22/30** on fresh tasks. Median CPU proposal time **0.037 ms**. | Compared with the official 8B Qwen baseline. The initial lead did not replicate. [Fitting script](scripts/p5_fit_router.py) · [Results](docs/benchmark-results/routing.json) |
| Grouped-query attention | **48/48** dense-reference checks passed. **64 KiB vs. 256 KiB** of K/V data at 256 positions with two shared K/V heads. | K/V payload for the tested shape. [Reproduction script](scripts/eval_grouped_attention.py) · [Results](docs/benchmark-results/grouped-attention.json) |

## Documentation

[Architecture](docs/architecture.md) · [Setup, tests, and reproduction](docs/reproduction.md) · [Evaluation report](docs/research-report.md) · [Attribution](docs/attribution.md)

MIT. See [LICENSE](LICENSE).
