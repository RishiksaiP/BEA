"""Local Docker transport discovery, readiness checks, and image builds."""

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}")
LOCAL_PIPE = re.compile(r"npipe:////\./pipe/[a-zA-Z0-9_.-]+")
ENGINE_FORMAT = (
    "{{.OSType}}|{{.ServerVersion}}|{{.MemoryLimit}}|{{.SwapLimit}}|"
    "{{.CPUCfsQuota}}|{{.PidsLimit}}|{{json .SecurityOptions}}"
)


class DockerUnavailable(ValueError):
    """The configured isolation backend cannot run."""


def _trusted_directories(workspace: Path | None) -> list[Path]:
    cwd = Path.cwd().resolve()
    return [
        directory
        for entry in os.get_exec_path()
        if (raw := Path(entry)).is_absolute()
        and (directory := raw.resolve()) != cwd
        and (workspace is None or not directory.is_relative_to(workspace))
    ]


def docker_environment(workspace: Path | None = None) -> dict[str, str]:
    env = {
        key: os.environ[key]
        for key in (
            "SYSTEMROOT",
            "WINDIR",
            "TEMP",
            "TMP",
            "TMPDIR",
            "HOME",
            "USERPROFILE",
            "LOCALAPPDATA",
            "PROGRAMFILES",
            "PROGRAMDATA",
        )
        if key in os.environ
    }
    env["PATH"] = os.pathsep.join(map(str, _trusted_directories(workspace)))
    return env


def docker_executable(workspace: Path | None = None) -> Path | None:
    # Never execute a same-named file resolved from the task or current directory.
    cwd = Path.cwd().resolve()
    filename = "docker.exe" if sys.platform == "win32" else "docker"
    for directory in _trusted_directories(workspace):
        found = shutil.which(str(directory / filename))
        if found:
            executable = Path(found).resolve()
            if executable.parent != cwd and (
                workspace is None or not executable.is_relative_to(workspace)
            ):
                return executable
    return None


@dataclass(frozen=True)
class DockerClient:
    executable: str
    endpoint: str
    workspace: Path | None = None

    @classmethod
    def discover(cls, workspace: Path | None = None) -> "DockerClient":
        executable = docker_executable(workspace)
        if executable is None:
            raise DockerUnavailable("Docker CLI is unavailable.")
        context = os.environ.get("DOCKER_CONTEXT")
        endpoint = None if context else os.environ.get("DOCKER_HOST")
        if not endpoint:
            env = docker_environment(workspace)
            for key in ("DOCKER_CONTEXT", "DOCKER_CONFIG"):
                if key in os.environ:
                    env[key] = os.environ[key]
            try:
                result = subprocess.run(
                    [
                        str(executable),
                        "context",
                        "inspect",
                        "--format",
                        "{{.Endpoints.docker.Host}}",
                    ],
                    cwd=executable.parent,
                    env=env,
                    capture_output=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=5,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as error:
                raise DockerUnavailable(f"Docker context inspection failed: {error}") from error
            if result.returncode:
                raise DockerUnavailable(
                    f"Docker context inspection failed: {result.stderr.strip()}"
                )
            endpoint = result.stdout.strip()
        if not (endpoint.startswith("unix:///") or LOCAL_PIPE.fullmatch(endpoint)):
            raise DockerUnavailable("Docker must use a local Unix socket or Windows named pipe.")
        return cls(str(executable), endpoint, workspace)

    def command(self, config: str, *args: str) -> tuple[str, ...]:
        return (self.executable, "--config", config, "--host", self.endpoint, *args)

    def _probe(self, *args: str) -> str:
        # An empty CLI config prevents automatic proxy environment injection.
        try:
            with TemporaryDirectory(prefix="bea-docker-") as config:
                result = subprocess.run(
                    self.command(config, *args),
                    env=docker_environment(self.workspace),
                    cwd=Path(self.executable).parent,
                    capture_output=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=8,
                    check=False,
                )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise DockerUnavailable(str(error)) from error
        stderr = result.stderr.strip()
        daemon_error = next(
            (
                line
                for line in stderr.splitlines()
                if line.startswith("Error response from daemon:")
            ),
            None,
        )
        if result.returncode or daemon_error is not None:
            raise DockerUnavailable(daemon_error or stderr or f"Docker exited {result.returncode}.")
        return result.stdout.strip()

    def engine_version(self) -> str:
        try:
            result = self._probe("info", "--format", ENGINE_FORMAT)
        except DockerUnavailable as error:
            raise DockerUnavailable(f"Docker Linux daemon unavailable: {error}") from error
        fields = result.split("|", maxsplit=6)
        if len(fields) != 7 or not all(fields[:2]):
            raise DockerUnavailable("Docker returned incomplete Linux daemon capabilities.")
        engine, version, *capabilities = fields
        if engine != "linux":
            raise DockerUnavailable("Docker must be running Linux containers.")
        limits, security = capabilities[:4], capabilities[4:]
        if (
            limits != ["true"] * 4
            or not security
            or "name=seccomp,profile=builtin" not in security[0]
        ):
            raise DockerUnavailable(
                "Docker requires memory, swap, CPU, PID limits and built-in seccomp."
            )
        return version

    def image_id(self, image: str) -> str:
        try:
            result = self._probe(
                "image",
                "inspect",
                "--format",
                '{{.Id}}|{{.Os}}|{{json (index .Config "Volumes")}}',
                image,
            )
        except DockerUnavailable as error:
            raise DockerUnavailable(
                f"Sandbox image {image} unavailable. Run bea sandbox build. {error}"
            ) from error
        try:
            identity, system, raw_volumes = result.split("|", maxsplit=2)
            volumes = json.loads(raw_volumes)
        except ValueError as error:
            raise DockerUnavailable("Docker returned invalid sandbox image metadata.") from error
        if not IMAGE_ID.fullmatch(identity) or system != "linux" or volumes not in (None, {}):
            raise DockerUnavailable("Sandbox image must be a Linux image with no declared volumes.")
        return identity

    def build(self, directory: Path, image: str) -> None:
        self.engine_version()
        try:
            with TemporaryDirectory(prefix="bea-build-") as temporary:
                config = Path(temporary) / "cli"
                context = Path(temporary) / "context"
                config.mkdir()
                context.mkdir()
                for name in ("Dockerfile.execution", ".dockerignore"):
                    shutil.copyfile(directory / name, context / name)
                plugins = Path(self.executable).parent.parent / "cli-plugins"
                if plugins.is_dir():
                    (config / "config.json").write_text(
                        json.dumps({"cliPluginsExtraDirs": [str(plugins)]}),
                        encoding="utf-8",
                    )
                subprocess.run(
                    self.command(
                        str(config),
                        "build",
                        "--tag",
                        image,
                        "--file",
                        str(context / "Dockerfile.execution"),
                        str(context),
                    ),
                    env=docker_environment(),
                    cwd=Path(self.executable).parent,
                    timeout=900,
                    check=True,
                )
        except (OSError, subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
            raise DockerUnavailable(f"Sandbox image build failed: {error}") from error


def sandbox_status(image: str) -> tuple[list[str], bool]:
    installed = docker_executable()
    lines = [
        f"Docker CLI {installed or 'unavailable'}",
        "Docker network disabled (none)",
    ]
    try:
        client = DockerClient.discover()
        version = client.engine_version()
    except DockerUnavailable as error:
        lines.extend(
            [
                f"Docker daemon or policy unavailable: {error}",
                f"Sandbox image {image} (availability unchecked)",
                "Isolated execution unavailable",
            ]
        )
        return lines, False
    lines.append(f"Docker Linux daemon ready (Engine {version})")
    try:
        identity = client.image_id(image)
    except DockerUnavailable as error:
        lines.extend([str(error), "Isolated execution unavailable"])
        return lines, False
    return [*lines, f"Sandbox image {image} ({identity})", "Isolated execution ready"], True
