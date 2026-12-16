# System architecture

BEA has two ordinary entry points. The Python CLI can run a scoped agent or a deterministic capability plan. The Electron workspace uses a typed IPC bridge to the same Python package. Local inference, tools, and verifiers each have a defined interface. The Windows Gecko build was tested separately during development.

## Agent lifecycle

1. The controller binds the task, selected workspace, approved tools and commands, and action and time budgets.
2. The model proposes a typed action using observed evidence and task state. For the scripted demo, a deterministic model backend supplies the same action type.
3. Registry dispatch checks the action and execution scope before calling a tool. The controller records the observation, updates hypotheses, and can retry within its limits.
4. The verifier checks the resulting workspace or output. The ledger persists decisions, checkpoints, and the verdict independently of the model's summary.

[Agent](../src/bea/core/agent.py) · [Typed actions](../src/bea/core/actions.py) · [Scope](../src/bea/execution/base.py) · [Budgets](../src/bea/core/budgets.py) · [Ledger](../src/bea/managed/ledger.py)

## Dependency plans and verification

A capability graph can resolve typed inputs from a prior node. The bundled allocation workflow calculates an exact rational total and passes it into a partition operation. Its checker verifies both conservation and the allowed remainder range. The graph journals state, propagates dependency failures, and can reserve capacity for a final verification step.

`COMMAND_PASSED` reports a pass from an operator-approved public command. The sealed evaluator checks an allowlisted candidate snapshot in fresh execution, protects held-out expected values from the worker, and checks protected source bytes, boundary inputs, and replay cases. Its verdict covers the declared fixture and acceptance criteria.

[Capability graph](../src/bea/managed/capability_graph.py) · [Exact arithmetic and partitioning](../src/bea/managed/intelligence_tools.py) · [Independent oracle](../src/bea/verification/oracle.py)

## Retrieval, memory, and personal use

The research reader records the source URL, retrieval time, and digest. A local experiment uses SQLite FTS5/BM25 to rank approved saved document lines. A verifier matches each returned span to its source snapshot, including the exact offsets. Quote integrity and semantic claim support are separate evaluation properties.

The managed ledger stores checkpoints and hash-linked audit events. SQLite also supports scoped text recall and explicit preferences. Electron has a separate local SQLite store for conversations and browser state. The desktop lets an operator select a project, inspect files, attach sources, and review a managed coding request before it runs.

[Research reader](../src/bea/research.py) · [Evidence ranker](../src/bea/managed/evidence_search.py) · [Desktop IPC](../apps/desktop/src/main/preload.ts) · [Desktop store](../apps/desktop/src/main/store.ts)

## Execution boundary

The CPU quickstart runs trusted repository fixtures on the host. Managed project commands use the Docker execution path with a scoped workspace, declared commands, runtime limits, and network controls. Browser evidence and model output are inputs to the controller. Tool authorization comes from the engagement and execution backend. The model registry keeps upstream identities separate from the logic that uses them.

[Docker entry point](../src/bea/execution/docker.py) · [Engagement manifest](../configs/engagement.example.yaml) · [Local model registry](../src/bea/models/registry.yaml)
