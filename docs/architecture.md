# Architecture

```mermaid
flowchart TD
    Task["Operator task and verifier command"] --> Loop["Agent loop and typed state"]
    Loop --> Model["Model backend"]
    Model --> Action["Selected hypothesis and validated action"]
    Action --> Registry["Tool registry and authorization"]
    Registry --> Execution["Execution backend"]
    Execution --> Observation["Observation and artifact hashes"]
    Observation --> Loop
    Loop --> Verifier["Independent verifier"]
    Verifier --> Loop
    Loop --> Recorder["Trajectory recorder"]
    Recorder --> Storage["Atomic JSON checkpoint"]
```

- **Task and state.** The operator chooses the objective and verifier. State keeps facts with evidence references, open questions, competing hypotheses, observations, actions, failure classifications, artifact hashes, and verifier history. The model receives the active hypothesis, selected recent evidence, and the remaining step budget.
- **Model backend.** The interface returns raw structured output so the loop can retain and classify malformed responses. The mock uses a fixed script. The Qwen adapter applies Qwen3's non-thinking prompt format and sends a JSON schema to Ollama's generation endpoint over loopback. It records the installed model digest.
- **Tool registry.** Pydantic validates the action envelope and the selected tool's arguments. The registry enforces tool availability. Unknown, malformed, and unauthorized calls produce observations without dispatch.
- **Execution backend.** The operator selects the backend, workspace, time limit, and scope. Both backends use exact command argv and script allowlists, read-oriented Git operations, and bounded stdout/stderr. Docker is the default. The tool registry receives the selected backend and its immutable execution context.
- **Verifier.** After an eligible action, the operator's command runs independently in the workspace. Only a successful verifier exit ends the run as successful. An ordinary failed assertion is feedback for the next step. Verifier launch errors and timeouts count toward the failure limit.
- **Recorder.** Each completed attempt stores its action, evidence, before/after state metadata, and verification. The final record contains the full state. An atomic replacement preserves the prior checkpoint if a write is interrupted.

## Hypotheses, progress, and termination

The model can propose a candidate and a literal check to apply to later tool or verifier output. A task may supply an initial working hypothesis. Qwen chooses how to test it, then can choose a different hypothesis after seeing evidence. BEA keeps the matched text and source step. A passing independent verifier resolves the active strategy and finishes the task. Resolution establishes the task outcome under that verifier. It leaves causal claims open to further testing.

The agent scores distinct observations, changed artifacts, evidence-backed hypothesis updates, new failure categories, and verifier results. Two steps without a new signal force reconsideration. Normalized calls are suppressed when they repeat under the same hypothesis and workspace revision. An immediate failed retry is suppressed across hypotheses. A changed artifact hash or changed verifier exit outcome permits another attempt. The run stops on verifier success or when it reaches its step or failure budget.

## Docker isolation boundary

BEA resolves the workspace and rejects broad mounts, known credential paths, links, special files, and nonlocal Docker transports. It checks Linux daemon support for resource limits and built-in seccomp and pins the configured image to its local image ID.

Each shell, Python, Git, and command-verifier invocation uses a fresh unprivileged Linux container. Docker mounts the workspace read-only at `/workspace` and excludes submounts. The root filesystem is read-only. A bounded `/tmp` tmpfs provides scratch space. Docker disables external networking, drops all Linux capabilities, applies no-new-privileges, keeps its built-in seccomp profile, and applies memory, swap, CPU, PID and file-descriptor limits. No host socket, environment, or device is passed into the container. The local Ollama connection stays in the controller.

Use a maintained Docker Engine with the host communication hardening in its default security profiles. [Docker seccomp profiles](https://docs.docker.com/engine/security/seccomp/)

The controller creates the container before attaching and starting it, then removes it by name on exit, timeout, or cancellation. An in-container watchdog backs up controller timeouts. If the daemon will not confirm removal, BEA aborts the run and records the failure. A host or daemon crash can still require operator cleanup.

The file tool stays in the controller and is the only path by which model actions can persist workspace changes. Both backends share canonical workspace path checks and atomic writes. The read-only bind prevents subprocesses from planting links or changing protected tests through the mount. The operator must keep the workspace free of secrets and concurrent writers. Protected paths do not prove the semantic integrity of a verifier that imports model-edited code.

On native Linux, a non-root controller uses its numerical UID/GID inside the container. Windows Docker Desktop and root controllers use UID/GID 65532. The Docker Desktop VM shares Windows paths without mapping a Windows SID to a container user. With rootless Docker or user-namespace remapping, the bind mount must be readable by the mapped identity. BEA never elevates the container to fix workspace permission errors.

## Trusted local execution

Local execution requires explicit selection and trust. Local child processes inherit the host user's privileges and can access its filesystem and network. On Windows, local timeouts terminate the direct process and a descendant may survive. Use the local backend only for trusted development.
