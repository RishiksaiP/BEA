"""Host capability probes with optional GPU and model diagnostics."""

import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryFile

from bea.core.config import Config
from bea.execution.docker_cli import sandbox_status
from bea.models.base import ModelError
from bea.runtime import model_provenance


def _probe(argv: list[str], timeout: int = 5) -> str:
    try:
        result = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def _workspace_status(path: Path) -> tuple[str, bool]:
    if not path.is_dir():
        return f"Missing workspace directory {path.resolve()}", False
    try:
        with TemporaryFile(dir=path) as probe:
            probe.write(b"BEA")
            probe.seek(0)
            readable = probe.read() == b"BEA"
    except OSError as error:
        return f"Workspace access failed ({error})", False
    return (
        f"Workspace {'read/write OK' if readable else 'read/write failed'} {path.resolve()}",
        readable,
    )


def diagnose(config: Config) -> tuple[list[str], bool]:
    version = ".".join(map(str, sys.version_info[:3]))
    git = _probe(["git", "--version"]) or "Git unavailable"
    gpus = _probe(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
    )
    driver = (
        re.search(r"CUDA(?: UMD)? Version:\s*([\d.]+)", _probe(["nvidia-smi"])) if gpus else None
    )
    if importlib.util.find_spec("torch") is None:
        torch = "PyTorch not installed"
    else:
        torch = (
            _probe(
                [
                    sys.executable,
                    "-c",
                    "import torch; print(f'PyTorch {torch.__version__}, "
                    "CUDA available {torch.cuda.is_available()}, built CUDA {torch.version.cuda}')",
                ],
                15,
            )
            or "PyTorch import or CUDA check failed"
        )
    workspace, workspace_ok = _workspace_status(config.execution.workspace)
    lines = [
        f"Python {version}",
        git,
        f"GPU / VRAM / driver {gpus}" if gpus else "NVIDIA GPU and VRAM unavailable via nvidia-smi",
        f"CUDA reported by NVIDIA driver {driver[1]}"
        if driver
        else "CUDA driver version unavailable",
        torch,
        workspace,
    ]
    model_ok = True
    if config.model.provider == "mock":
        lines.append("Model mock (deterministic, no accelerator required)")
    else:
        try:
            provenance = model_provenance(config.model)
        except (ModelError, ValueError) as error:
            lines.append(str(error))
            model_ok = False
        else:
            artifact = provenance.inference_artifact
            lines.extend(
                [
                    f"Model {provenance.model_id} ({provenance.role})",
                    f"Runtime {provenance.runtime} ({artifact.quantization})",
                    f"Pinned GGUF SHA-256 {artifact.sha256}",
                ]
            )
            if provenance.ollama_manifest_sha256:
                lines.append(f"Installed manifest SHA-256 {provenance.ollama_manifest_sha256}")
    lines.append(f"Ollama CLI {shutil.which('ollama') or 'unavailable'}")
    process_status = "enabled" if config.execution.scope.trusted_processes else "disabled"
    lines.append(f"Trusted local subprocesses {process_status}")
    lines.append(f"Configured execution backend {config.execution.backend}")
    if config.execution.backend == "local":
        lines.append("Local execution has host filesystem and network permissions.")
    docker_lines, docker_ready = sandbox_status(config.execution.image)
    lines.extend(docker_lines)
    backend_ok = docker_ready or config.execution.backend == "local"
    return lines, sys.version_info >= (3, 12) and workspace_ok and model_ok and backend_ok
