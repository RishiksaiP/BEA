# BEA technical notes

The CLI demos use the same tool registry, controller, and verification interfaces as the agent runtime. The recovery demo supplies scripted model decisions for reproducibility. The historical experiments below use live inference or explicit numerical controls as labeled.

## Run the tests

```sh
uv run --locked python -c "from pathlib import Path; Path('.bea').mkdir(exist_ok=True)"
uv run --locked pytest -q --basetemp=.bea/pytest
```

These checks cover action validation, approval, evidence offsets, workflow recovery, and persistence. The desktop has its own tests below.

## An evaluation that changed the implementation

The three-module inventory repair exposed two different problems. At one seed the direct specialist produced a correct revision but ran out of actions before public verification. At the other, the private oracle found a negative-input error. The revised profile batched authorized source reads while charging each read against the tool budget. It reserved the final action for the approved public command. Under fresh replay the original profile verified 0/2 and the revised profile verified 2/2. This compares two seeds on one fixture and tests the combined change. It does not isolate the effects of batching and verification reserve.

The agent cannot award itself a pass. The independent evaluator checks candidate bytes, protected files, public behavior, and held-out cases. The repository preserves the difference between `COMMAND_PASSED` for a successful operator command and `VERIFIED_SUCCESS` for a trusted oracle result.

[Matched results](benchmark-results/engineering-repair.json) · [Run loop](../src/bea/core/agent.py) · [Oracle](../src/bea/verification/oracle.py) · [Paired evaluation runner](../scripts/compare_local_models.py)

## Numerical and ML code samples

| Sample | Method | Measured result and limits |
| --- | --- | --- |
| [Grouped-query attention](../scripts/eval_grouped_attention.py) | Scaled dot products, online softmax with max-rescaling, and shared K/V heads. A separate dense computation checks the result. | **48/48** trials, max absolute error **8.88e-15** with Python floating-point accumulation. K/V payload falls from **256 KiB to 64 KiB** at 256 positions with two KV heads instead of eight. No runtime speed or model quality claim. [Raw results](benchmark-results/grouped-attention.json) |
| [CUDA vector kernel](../scripts/eval_cuda_vector.py) | One FP32 element per thread, bounds check, contiguous loads/stores, driver-JIT PTX. Runs against cuBLAS SAXPY with alpha = 1 and a CPU reference. | At **4,194,305** elements the local median was **18.71 µs** versus **27.02 µs** on one RTX 5070 Ti. Both matched the CPU for all three tested sizes. CUDA event times exclude transfers. [Raw timings](benchmark-results/cuda-vector.json) |
| [CPU classifier fitting](../scripts/p5_fit_router.py) and [inference](../src/bea/managed/routing_specialist.py) | TF-IDF unigrams/bigrams, six-class logistic regression and a 16-unit ReLU MLP. Scikit-learn fits the models. BEA exports weights and implements a sparse CPU forward pass. | With 120 training examples, logistic regression verified **18/24** initially and **21/30** on the fresh cohort. The matched 8B reference scored **17/24** and **22/30**. The learned router remains experimental. [Selected results](benchmark-results/routing.json) |

The grouped attention demo uses the standard library and requires no model download.

```sh
uv run --locked python scripts/eval_grouped_attention.py --output .bea/attention-results.json
```

Choose a new output path to repeat the demo. Its saved result contains the tested configurations and the source digest. The source implements published methods. [Grouped-query attention](https://aclanthology.org/2023.emnlp-main.298/) · [Online softmax](https://arxiv.org/abs/1805.02867) · [NVIDIA cuBLAS](https://docs.nvidia.com/cuda/cublas/) · [scikit-learn](https://scikit-learn.org/stable/)

![Archived numerical results comparing grouped and expanded attention payloads, and median CUDA kernel times at three sizes](assets/numerical-results.png)

The chart renders the archived JSON only. To regenerate it, run `uv run --locked --with matplotlib==3.10.8 python scripts/plot_benchmarks.py .bea/numerical-results.png`.

### Fit the CPU baselines

The bundled MIT-licensed routing data contain 120 synthetic training examples. The fitter checks their recorded identities and trains both classifiers on 30-, 60-, and 120-example subsets. It writes six model JSON files and a fit summary. The recorded held-out cohorts remain separate from the exported training data.

```sh
uv run --locked --with scikit-learn==1.8.0 --with psutil==7.2.2 python scripts/p5_fit_router.py experiments/routing/training.json .bea/routing-fit
```

This command verifies the training path. Historical held-out scores are archived in the [routing results](benchmark-results/routing.json).

### Repeat the GPU kernel control

On Windows with an NVIDIA GPU, use an installed CUDA 13 runtime and cuBLAS DLL directory. The driver JIT-compiles the included PTX. The script checks the result against both CPU and cuBLAS controls at three sizes, then records the seven timing samples for each size. Pass an unused output path.

```powershell
uv run --locked python scripts/eval_cuda_vector.py --toolkit $cudaDllDirectory --output .bea/cuda-vector.json
```

The archive reflects one RTX 5070 Ti. Exact timings depend on the driver, device, and concurrent workload. The [P5 adapter loop](../scripts/p5_grounded_fit.py) and [inference benchmark driver](../scripts/profile_local_gpu.py) are supplied for inspection and require provisioned local model artifacts and their compatible runtimes. The [research report](research-report.md) describes which reported runs require protected evaluator inputs.

## Retrieval and SQLite

The in-memory FTS5 example indexes synthetic document lines, uses SQL parameters for search, and retains each line’s source identity and character offset. The verifier compares the returned text and offsets back to the saved source. This is lexical retrieval with exact provenance. The regression tests cover permission denial, altered offsets, document revisions, and query limits.

```sh
uv run --locked python -c "from pathlib import Path; Path('.bea').mkdir(exist_ok=True)"
uv run --locked pytest -q --basetemp=.bea/retrieval-tests tests/integration/test_specialist_evidence.py
```

The file-backed ledger uses SQLite for run state and hash-linked audit events. The desktop uses a separate SQLite store for workspace state. [FTS5 index](../src/bea/managed/evidence_search.py) · [Ledger](../src/bea/managed/ledger.py) · [Desktop store](../apps/desktop/src/main/store.ts)

## Optional live model

The quickstart above is the supported hardware-independent review path. To try live inference, first provision the exact registered model artifact in Ollama or a compatible local llama-server. Model weights ship separately. The [registry](../src/bea/models/registry.yaml) identifies the artifact and digest. Use the [Ollama profile](../configs/models/qwen3_8b.yaml) or adapt the [llama-server profile](../configs/models/llama.example.yaml) to your local artifact path and loopback service. Run `uv run --locked bea doctor --config PROFILE` to check the runtime.

With Docker running in Linux-container mode, `uv run --locked bea sandbox build` builds the verifier image. `uv run --locked python scripts/run_demo.py --backend docker --model qwen --repair` uses the pinned Ollama profile on the disposable calculator fixture. Model decisions may vary. For other projects, use a dedicated workspace and review the [engagement manifest](../configs/engagement.example.yaml) before granting writes or execution.

## Optional desktop workspace

The included desktop source is the React/TypeScript Electron workspace. It uses a Python JSONL bridge, a project tree, a code editor, and task activity. Use the CLI quickstart to evaluate the engine without the desktop dependencies.

On Windows, after the root `uv sync --locked`, run the following in PowerShell with Node 22.12+ or 24.x. The environment variables point the UI at the interpreter in this checkout.

```powershell
$env:BEA_DESKTOP_ROOT = (Get-Location).Path
$env:BEA_DESKTOP_PYTHON = Join-Path $env:BEA_DESKTOP_ROOT '.venv\Scripts\python.exe'
Set-Location apps/desktop
npm ci
npm run dev
```

Use `npm run build` to compile the UI without launching it. Run `npm test` from `apps/desktop` to check saved layout compatibility, navigation policy, and project file boundaries. Live Chat and managed runs require the model and Docker setup described above. [Frontend](../apps/desktop/src/renderer/App.tsx) · [IPC](../apps/desktop/src/main/preload.ts) · [Python bridge](../apps/desktop/backend.py)
