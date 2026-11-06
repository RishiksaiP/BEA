# BEA

## What BEA is

Beatrice Engine for Autonomy is an experimental local autonomous cybersecurity research agent focused on tool use, verification, structured state, and learning from executable trajectories.

## BEA 0.2C

BEA tracks observed facts, open questions, and competing hypotheses while it runs bounded tasks. Autonomous runs default to Docker isolation and the pinned abliterated Qwen3-8B foundation. Use `--model mock` for deterministic runs without a GPU or model download.

## Architecture

A task becomes typed world state. The model chooses a hypothesis and one action. BEA validates both, dispatches the action, and tests the hypothesis against available evidence. The verifier decides task success. The trajectory records the state and evidence behind each decision. See [Architecture](docs/architecture.md).

## Requirements and installation

Python 3.12+, Git, and [uv](https://docs.astral.sh/uv/getting-started/installation/). Isolated execution also needs a local Linux Docker daemon or Docker Desktop in Linux-container mode, with CPU, memory, swap, PID limits and the built-in seccomp profile. GNU Make provides convenience targets.

```sh
uv sync --locked
uv run --locked bea sandbox build
uv run --locked bea sandbox status
uv run --locked bea doctor --model mock
```

The default local model is Huihui-Qwen3-8B-abliterated-v2 Q4_K_M, a roughly 5 GB GGUF for inference through Ollama. Start Ollama on loopback in local-only mode (`OLLAMA_NO_CLOUD=1`). The installation guide covers the pinned artifact and the separate Safetensors training checkpoint. [Model setup and provenance](docs/models.md)

## Running BEA

Place a Python project with a test suite in a dedicated, secret-free directory. A zero exit from the operator's `--verify` command produces `COMMAND_PASSED`. `VERIFIED_SUCCESS` requires a trusted task manifest and its full verification gates.

```sh
uv run --locked bea run --backend docker --config configs/models/qwen3_8b.yaml --workspace workspace/my-project --verify "pytest -q" "Fix the failing tests"
uv run --locked bea tools
uv run --locked bea version
```

`--verify` is parsed as argv with POSIX-style quoting and launched without a shell. The default mock CLI performs a deterministic directory listing. Use the demo to exercise a full mock repair.

To work with trusted code on the host, explicitly select `--backend local --trust-workspace`. To inspect local development readiness, use `bea doctor --config configs/environments/local.yaml`.

## Running the demo

```sh
make demo
uv run --locked python scripts/run_demo.py --backend docker --model qwen --repair
```

The recovery demo begins with a report that pytest cannot collect the tests. The mock sees failed assertions, drops the collection hypothesis, and switches to inspecting and repairing the implementation. Qwen chooses its own action sequence from the same report. Each run creates a fresh fixture and reports its JSON trajectory path. Use `make demo-local` or `--backend local` for a trusted local run.

## Evaluating recovery

```sh
uv run --locked bea eval recovery --trials 3 --jobs 2
uv run --locked bea eval recovery --ablate --trials 3 --jobs 4
uv run --locked bea eval replay logic --workspace workspace/my-project
```

The benchmark compares the simple loop, the original structured loop, and the action-first structured loop on eight repair cases and one immutable control. All arms share the selected model, seeds, tools, step limit, task wording, and Docker verifier. The action-first policy uses a compact prompt and optional hypothesis annotations. Use `--arm` to select individual arms or `--ablate` to test each policy component against the full action-first version. Select the official Qwen control with `--model qwen-official-baseline`. The runner saves `table.txt`, `trials.jsonl`, and `summary.json`. Control trials are reported separately from repair success rates.

The benchmark and replay commands use controller-owned manifests. The oracle copies declared artifacts into read-only snapshots, mounts a read-only driver, and runs candidate workers without workspace startup hooks. The controller evaluates basic checks, hidden checks, boundary cases, and invariants. A second fresh sandbox must pass the full suite and a replay holdout. Sensitive workspace files trigger an additional clean pass. The runner independently re-audits each accepted artifact before counting it.

## Configuration

`configs/default.yaml` documents defaults, `configs/models/qwen3_8b.yaml` sets Qwen runtime options, and `configs/environments/` contains Docker and trusted local profiles. Each file can be loaded separately with `--config`. Combine sections in one YAML file when customizing both model and execution. Relative paths are resolved from the working directory. Environment overrides are listed in `.env.example`. Keep the operator's `.env` outside the mounted workspace.

## Development and testing

```sh
make check
make sandbox-check
make doctor
make demo
```

Without Make, run `uv run --locked ruff check`, `uv run --locked ruff format --check`, `uv run --locked mypy`, and `uv run --locked pytest`. The regular suite skips live Docker tests if its prerequisites are absent. `make sandbox-check` requires them. See [Development](docs/development.md) for the equivalent command and the trajectory schema.

## Project structure

```text
configs/      defaults, model profile, execution policy
docker/       minimal Linux execution image
docs/         architecture and development
scripts/      doctor wrapper and demo entry point
src/bea/      CLI, core, models, tools, execution, verification, trajectories
tests/        unit tests, integration test, and demo fixture
trajectories/ generated run records
workspace/    local task inputs and demo copies
```

## Roadmap

Use the recovery benchmark to identify and address regressions in structured recovery before expanding agent capabilities.

## Security and authorized use

Use BEA only on owned or explicitly authorized systems and isolated labs. Docker mounts the workspace read-only for commands and the verifier. The file tool handles edits. Keep credentials and any data you want to withhold from model-controlled code outside the workspace. Local subprocesses require opt-in and run with the host user's filesystem and network permissions. Review trajectory files before sharing them. [Isolation boundary](docs/architecture.md)

## License

[MIT](LICENSE)
