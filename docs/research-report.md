# BEA research report

Rishik Panjugala · Independent technical report

## Abstract

BEA is a local personal assistant and an experimental runtime for tool-using models. I used it to study whether task completion can be verified independently, whether execution policies help under a fixed budget, and when a cheaper local method can substitute for an LLM. On one sealed repair fixture, a combined source-read and verification-reserve intervention moved verified completion from 0/2 to 2/2. A later, different eight-action repair rejected all four specialist approaches. SQLite FTS5 matched the aggregate evidence-selection score of two local models on a small lexical task and missed both paraphrase trials. A Python attention reference verified all 48 synthetic comparisons. These results describe specific workloads and baselines.

## Motivation and questions

I wanted an assistant that could gather sources, work in a project, and show the evidence behind its actions. I separated three questions that are easy to confuse in a demo.

1. Did the system run the intended action and finish the task defined by the evaluator?
2. Does a technique that helps one repair transfer to a new project under the same or tighter limits?
3. Which parts of the task need a model, and which can use less time or memory with an exact method?

BEA interleaves model decisions with tool observations, an approach related to ReAct. The project puts tool eligibility and terminal acceptance in the controller and evaluates candidate behavior separately. The attention code implements grouped-query attention and online softmax. The adapter study uses established LoRA and QLoRA methods. [ReAct](https://arxiv.org/abs/2210.03629) · [Grouped-query attention](https://aclanthology.org/2023.emnlp-main.298/) · [Online softmax](https://arxiv.org/abs/1805.02867) · [LoRA](https://arxiv.org/abs/2106.09685) · [QLoRA](https://arxiv.org/abs/2305.14314)

## System and methodology

The [architecture](architecture.md) traces a request from the desktop or CLI through typed planning, scoped tools, persisted observations, and an independent verifier. The test harness records model identity, seeds, budget, outcome, and candidate or verifier digests where available. A model's final answer is retained as evidence of what it claimed. The evaluator checks output separately.

Within a matched engineering cohort, the task, starting files, replays, and budgets were held fixed across arms. The two-seed inventory trial used one three-module repo. The adaptive cohort used two distinct project families with seeds 93 and 94, 12 model actions, 16 tool calls, 90,000 tokens, and 100 seconds. The later warehouse trial used seed 317 and eight model actions. Repeated seeds on the same fixture count as repeated attempts, with the fixture remaining the unit of task diversity. [Inventory trials](benchmark-results/engineering-repair.json) · [Adaptive and warehouse trials](benchmark-results/adaptive-engineering.json)

## Results

### Engineering reliability

In the original eight-action benchmark controls, the 1I profile verified **24/24** and the 1J profile verified **21/24** across seeds 42–44. Configuration repair fell from **3/3 to 0/3**. Phase 1J completed the retry arithmetic while repeatedly leaving the output format and logging settings incompatible with the task. No impossible control was reported successful in either run. [Archived original benchmark controls](benchmark-results/early-baselines.json)

The baseline inventory trial found two different failure modes. One seed reached correct bytes without running the final public verifier. At the other seed the helper mishandled negative quantities. Batching source reads and reserving final verification produced two accepted runs on that fixture. The intervention tested both changes together.

| Study | Comparison | Outcome |
| --- | --- | --- |
| Three-module inventory | Direct specialist vs. batched reads with final verification reserved | **0/2 vs. 2/2** |
| Two-project, 12-action cohort | Direct GPT-OSS, handoff, static graph, dependency tracking, adaptive graph, adaptive graph with delegated review | **1/4, 3/4, 3/4, 3/4, 4/4, 2/4**, respectively. An additional reapplied P0 profile scored **1/4**. |
| Warehouse, eight-action cohort | Reapplied P0 profile, direct GPT-OSS, handoff, and adaptive graph with delegated review | **0/4 overall**. All four preserved protected files and exhausted the action limit. |

The earlier adaptive graph result shows that reserving verification and directing attention to dependencies warrants testing. The later workload changes the task, seed, and limit. A controlled budget sweep on the same frozen tasks would be needed to attribute the difference. One public-test pass in the earlier two-project cohort failed sealed replay. The controller recorded the rejection separately. [Trial records](benchmark-results/adaptive-engineering.json)

### Retrieval and lightweight routing

FTS5 searches normalized terms over saved source lines. The oracle required the expected source, line, and exact excerpt. The experiment used six synthetic fixtures and two seeds. Correct abstention on the absent-evidence case counted as success. Literal matching verified **4/12**. FTS5, Huihui, and GPT-OSS each verified **10/12**. FTS5 missed both paraphrase attempts. Huihui returned an irrelevant line on both absent-evidence attempts, while GPT-OSS did not produce typed output for those attempts. A graph coupling retrieval with exact allocation verified **4/4** on its two cases and two seeds. [Retrieval results](benchmark-results/retrieval.json) · [SQLite FTS5](https://www.sqlite.org/fts5.html)

The six-class router used TF-IDF unigram and bigram features with logistic regression and a 16-unit ReLU MLP. The experiments trained on 30, 60, and 120 synthetic examples. At 120, logistic regression scored **18/24** versus **17/24** for the official Qwen baseline. On the independent 30-case cohort, the frozen logistic classifier scored **21/30** versus **22/30** for official Qwen in each repeat. Its median routing latency was **0.037 ms** compared with **214–221 ms** for the local Qwen calls. These measurements cover route proposals with trusted downstream arguments. The first accuracy lead did not replicate. [Selected routing data](benchmark-results/routing.json) · [Fitting code](../scripts/p5_fit_router.py) · [CPU inference](../src/bea/managed/routing_specialist.py)

### Model and tool comparisons

A ten-case Gecko screen at seed 73 used paired tasks in conversation, continuity, reasoning, research, and browser reading. Huihui verified **10/10**, Official Qwen and GPT-OSS each **9/10**, MiMo **7/10**, and Gemma **6/10**. The Gemma browser cases timed out, while MiMo returned incomplete browser results. In the separate 54-trial tool matrix, Huihui verified **0/6 native, 5/6 structured, and 5/6 hybrid**. MiMo verified **5/6, 2/6, and 5/6** respectively. Official Qwen verified **5/6** in all three modes. The small samples motivated retaining the existing default and evaluating transports per model. [Per-model scores, latencies, token usage and resource measurements](benchmark-results/model-comparisons.json)

### Numerical and inference efficiency

For one query head, the reference computes scores $s_i=q^T k_i/\sqrt{d}$ and a softmax-weighted sum of the value vectors. The grouped implementation maps query head $h$ to KV head $\lfloor h/(H/G)\rfloor$, where $H$ is the number of query heads and $G$ divides $H$. As each score arrives, its running maximum $m'$ rescales the existing normalizer $l$ and weighted numerator $a$.

$$l'=l e^{m-m'}+e^{s_i-m'},\qquad a'=a e^{m-m'}+v_i e^{s_i-m'}.$$

The experiment uses eight query heads, per-head width 16, one query per head, and float32 K/V arrays shaped `[G, sequence length, 16]` for each of K and V. It compares explicit expansion to `[8, sequence length, 16]`. Sequence lengths were 1, 8, 64, and 256, KV head counts 1, 2, 4, and 8, and seeds 42–44. The absolute tolerance was `1e-12`. All **48/48** trials passed, with maximum error **8.88e-15** using Python floating-point accumulation. Payload is $2GTd\cdot4$ bytes, so at 256 positions two KV heads use **64 KiB** against **256 KiB** in the expanded reference. The memory calculation covers only those stored K/V arrays. [Code](../scripts/eval_grouped_attention.py) · [Trial sizes and errors](benchmark-results/grouped-attention.json)

The driver-JIT FP32 vector-add experiment compared contiguous one-thread-per-element PTX with cuBLAS SAXPY at $\alpha=1$ and verified the output against a CPU reference. At 4,194,305 elements, the median was **18.71 µs vs. 27.02 µs** on one RTX 5070 Ti. At 131,071 elements it was **4.28 µs vs. 4.36 µs**. Both implementations verified at all three tested sizes. Seven samples timed groups of 20 launches with transfers outside the measured interval. [CUDA harness](../scripts/eval_cuda_vector.py) · [Raw timings](benchmark-results/cuda-vector.json) · [cuBLAS reference](https://docs.nvidia.com/cuda/cublas/)

On a closed evidence fixture, the local model verified **9/9** with cold raw prompts, warm prefix reuse, and compact cold prompts. Median model wall time was **633 ms, 294 ms, and 306 ms**, respectively. The compact arm received required source IDs in advance. In a separate placement experiment, CPU experts reduced sampled VRAM from **12,402 to 2,805 MiB** while coding-request latency rose from **1.23 to 7.94 s**, and both arms verified **0/2**. These results cover one workstation and the specified inference workloads. [Archived profiling measurements](benchmark-results/inference-profiling.json) · [CUDA benchmark driver](../scripts/profile_local_gpu.py)

### Adaptation and reviewed learning

Rank-eight LoRA and activated LoRA targeted query and value projections of a frozen 8B checkpoint with NF4 weights and BF16 compute. The matched runs used 24 examples and 24 optimizer steps. Both adapters verified **30/36**, the optimized prompt **1/36**, and the deterministic source contract **36/36**. Both adapters missed all three required clarification controls. Peak training allocation was **6.29 GiB**, with **10.48 GiB reserved**. The project used upstream PyTorch, Transformers, PEFT and bitsandbytes. The experiment adapted pretrained weights. The small scikit-learn classifiers were fitted from labeled data. [Training loop](../scripts/p5_grounded_fit.py) · [Scoring aggregates](benchmark-results/adapter-evaluation.json)

In a reviewed source-generation experiment, two BEA-generated changes together passed **8/8** fresh cases compared with **4/8** on the frozen baseline. Each change alone passed **5/8**. The original agent run lacked final public verification. A reviewer ran those tests and formatted the exact candidate before final checks. The comparison measures a reviewed candidate, with a separate agent-only outcome. [Reviewed result](benchmark-results/reviewed-learning.json)

An earlier procedure transfer study produced a GPT-OSS-generated block-billing function that verified **4/4** repeated attempts over two new fixture families and **2/2** fixed-rate controls. The existing fixed-rate behavior verified **0/4** transfer attempts and **2/2** controls. An externally composed exact partitioner also passed both distinct new families. Both Huihui generation variants exhausted their action limits. A deliberately overfit candidate passed the supplied example and was rejected by sealed replay. This study evaluated a frozen generated implementation and has an exact deterministic comparator. [Transfer and negative control results](benchmark-results/procedure-transfer.json) · [Scoped execution of generated tools](../src/bea/managed/executable_skill.py)

### Assistant behavior in the desktop

The installed Gecko build passed three redirect-and-correction cases when checking the committed page and selected tab. In a separate eight-case Chat suite, the production profile passed **7/8** and a coverage profile passed **6/8**. Both made one incorrect completion claim. The baseline supplied an incorrect date from the correct publisher, and the coverage variant gained that case while losing coverage elsewhere. Production kept the original profile. These checks ran on a Windows development build with isolated browser data. The screenshot on the README shows the separately buildable Electron workspace. [Action receipt handling](../src/bea/desktop_actions.py) · [Chat verification evidence](benchmark-results/desktop-evaluation.json)

## Limitations and next experiments

- Evaluate verifier failures across independently authored repos. Report pass rate, false accepts, failure categories, and paired outcomes at several fixed budgets.
- Test lexical retrieval against semantic baselines on paraphrase and absent-evidence controls. Exact quote provenance alone cannot score factual support for a generated claim.
- Measure calibration and abstention for small routers at matched downstream completion rates. Compare on new families rather than tuning to an already reported cohort.
- Use frozen evaluators to test whether learning from past failures improves future tasks. Keep source generation, human review, and deployment decisions separately attributable.
- Measure real wall time and GPU memory for a production attention implementation before drawing conclusions from the Python payload study.

## Reproducibility and attribution

The CPU quickstart exercises the real controller using scripted decisions. The attention reference and focused tests run without model weights. The [reproduction guide](reproduction.md) maps commands to expected output and lists hardware and artifact prerequisites for additional studies. Historical results use the models, fixtures, and conditions recorded in the corresponding reports. Protected cases and private run inputs remain with the original evaluation, so those exact live trials require access to the original harness inputs.

Rishik Panjugala directed BEA’s design, integration, and evaluation with AI-assisted development. The project uses published algorithms, third-party runtimes, and upstream pretrained weights. The repository is an independent software project with a technical report. [Software citation](../CITATION.cff)
