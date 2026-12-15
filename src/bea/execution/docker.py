"""Read-only workspace mounts and one unprivileged Linux container per command."""

import os
import sys
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

from bea.core.config import ExecutionConfig
from bea.core.observations import Failure, Observation
from bea.execution.base import ExecutionContext, ExecutionError
from bea.execution.docker_cli import DockerClient, DockerUnavailable, docker_environment
from bea.execution.policy import ExecutionPolicy
from bea.execution.process import run_process
from bea.execution.workspace import EXECUTABLE_NAME, WorkspaceExecutionBackend, check_entry, deny

MOUNT = PurePosixPath("/workspace")
CONTAINER_ENV = {
    "PATH": "/usr/local/bin:/usr/bin:/bin:/usr/local/cargo/bin",
    "HOME": "/tmp",
    "TMPDIR": "/tmp",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    "PYTEST_ADDOPTS": "-p no:cacheprovider",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_OPTIONAL_LOCKS": "0",
    "GIT_ALLOW_PROTOCOL": "",
    "GIT_NO_LAZY_FETCH": "1",
    "GIT_TERMINAL_PROMPT": "0",
}
SENSITIVE_NAMES = frozenset(
    {
        ".ssh",
        ".aws",
        ".docker",
        ".kube",
        ".gnupg",
        ".git-credentials",
        ".netrc",
        ".npmrc",
        ".pypirc",
        "id_rsa",
        "id_ed25519",
        "docker.sock",
    }
)


class SandboxCleanupError(ExecutionError):
    """Stop the run when the daemon cannot confirm sandbox removal."""

    def __init__(self, name: str) -> None:
        super().__init__(
            f"Docker could not confirm removal of sandbox {name}.", Failure.SANDBOX_ERROR
        )


def _check_name(name: str) -> None:
    folded = name.casefold()
    if folded in SENSITIVE_NAMES or folded == ".env" or folded.startswith(".env."):
        raise deny(f"Credential-bearing paths cannot be shared with Docker: {name!r}")


def _validate_root(root: Path) -> None:
    home = Path.home().resolve()
    protected = [Path(__file__).resolve(), home, Path(sys.prefix).resolve()]
    sensitive = [home / part for part in (*SENSITIVE_NAMES, "AppData", ".config")]
    if os.name == "nt":
        sensitive.extend(
            Path(os.environ[key]).resolve()
            for key in ("SYSTEMROOT", "ProgramFiles", "ProgramData")
            if os.environ.get(key)
        )
    else:
        sensitive.extend(map(Path, ("/etc", "/proc", "/sys", "/dev", "/run")))
    if (
        root == root.parent
        or str(root).startswith("\\\\")
        or any(character in str(root) for character in ',"\r\n')
        or any(path.is_relative_to(root) for path in protected)
        or any(root.is_relative_to(path) for path in sensitive)
    ):
        raise deny("Docker requires a dedicated project directory as the workspace.")


def _validate_tree(root: Path) -> None:
    directories = [root]
    entries = 0
    while directories:
        with os.scandir(directories.pop()) as listing:
            for item in listing:
                entries += 1
                if entries > 100_000:
                    raise deny("The Docker workspace exceeds 100,000 filesystem entries.")
                _check_name(item.name)
                check_entry(Path(item.path))
                if item.is_dir(follow_symlinks=False):
                    directories.append(Path(item.path))


def _container_user() -> str:
    # Docker Desktop exposes the VM's view of NTFS. No Windows SID is passed in.
    if sys.platform != "win32":
        uid, gid = os.getuid(), os.getgid()
        if uid > 0:
            return f"{uid}:{gid if gid > 0 else 65532}"
    return "65532:65532"


class DockerExecutionBackend(WorkspaceExecutionBackend):
    def __init__(self, config: ExecutionConfig) -> None:
        root = config.workspace.resolve(strict=True)
        _validate_root(root)
        if not root.is_dir():
            raise ValueError("Docker workspace must be an existing directory.")
        _validate_tree(root)
        try:
            self.client = DockerClient.discover(root)
            engine_version = self.client.engine_version()
            image_id = self.client.image_id(config.image)
        except DockerUnavailable as error:
            raise DockerUnavailable(
                f"Configured isolated execution backend is unavailable. {error}"
            ) from error
        context = ExecutionContext(
            ExecutionPolicy(
                backend="docker",
                workspace=root,
                timeout_seconds=config.command_timeout_seconds,
                isolated=True,
                network_enabled=False,
                resources=config.resources,
                image=config.image,
                image_id=image_id,
                engine_version=engine_version,
                workspace_read_only=True,
            ),
            config.scope,
        )
        super().__init__(config, context)
        self.user = _container_user()

    def _execution_path(self, path: Path) -> str:
        return str(MOUNT / path.relative_to(self.root).as_posix())

    def _path(self, name: str, *, write: bool = False) -> Path:
        path = super()._path(name, write=write)
        for part in path.relative_to(self.root).parts:
            _check_name(part)
        return path

    def _create_args(
        self,
        name: str,
        cwd: str,
        argv: tuple[str, ...],
        *,
        snapshot: Path | None = None,
        probe: Path | None = None,
    ) -> tuple[str, ...]:
        policy = self.context.policy
        limits = policy.resources
        assert limits is not None and policy.image_id is not None
        environment = tuple(
            arg for key, value in CONTAINER_ENV.items() for arg in ("--env", f"{key}={value}")
        )
        workspace = self.root if snapshot is None else snapshot
        verifier_mount = (
            ("--mount", f"type=bind,source={probe},target=/verifier/probe.py,readonly")
            if probe is not None
            else ()
        )
        return (
            "create",
            "--name",
            name,
            "--rm",
            "--pull",
            "never",
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            self.user,
            "--ipc",
            "none",
            "--cgroupns",
            "private",
            "--init",
            "--no-healthcheck",
            "--log-driver",
            "none",
            "--memory",
            limits.memory,
            "--memory-swap",
            limits.memory,
            "--cpus",
            str(limits.cpus),
            "--pids-limit",
            str(limits.pids),
            "--ulimit",
            "nofile=256:256",
            "--ulimit",
            "core=0:0",
            "--tmpfs",
            "/tmp:rw,nosuid,nodev,noexec,size=64m,mode=1777",
            "--mount",
            f"type=bind,source={workspace},target={MOUNT},readonly,bind-recursive=disabled",
            *verifier_mount,
            "--workdir",
            cwd,
            *environment,
            "--entrypoint",
            "/usr/bin/timeout",
            policy.image_id,
            "-s",
            "KILL",
            f"{policy.timeout_seconds + 2:g}",
            *argv,
        )

    async def _remove(self, config: str, name: str) -> None:
        for _ in range(2):
            try:
                result = await self._docker(config, ("rm", "--force", name), 8)
            except OSError:
                continue
            if result.success or "No such container" in result.stderr:
                return
        raise SandboxCleanupError(name)

    async def _docker(self, config: str, args: tuple[str, ...], timeout: float) -> Observation:
        return await run_process(
            self.client.command(config, *args),
            Path(self.client.executable).parent,
            docker_environment(self.root),
            timeout,
            self.output_limit,
        )

    async def _run(self, argv: tuple[str, ...], cwd: Path) -> Observation:
        if not argv or not EXECUTABLE_NAME.fullmatch(argv[0]):
            raise deny("Use an executable name without a directory or shell syntax.")
        if not cwd.is_dir():
            raise deny("Command working directory must exist in the workspace.")
        _validate_tree(self.root)
        in_container = self._execution_path(cwd)
        if argv[0] == "git":
            argv = ("git", "-c", f"safe.directory={in_container}", *argv[1:])
        if argv[0] == "python":
            argv = ("python", "-B", "-X", "utf8", *argv[1:])
        return await self._container(argv, in_container)

    def snapshot_bytes(self, name: str) -> bytes:
        """Read one operator-declared artifact using the normal workspace boundary."""
        target = self._path(name)
        with target.open("rb") as stream:
            data = stream.read(65537)
        if len(data) > 65536:
            raise deny("Verification artifacts are limited to 64 KiB each.")
        return data

    async def verify_candidate(self, snapshot: Path, argv: tuple[str, ...]) -> Observation:
        """Run an operator-selected verifier against a detached read-only candidate."""
        if (
            snapshot.is_relative_to(self.root)
            or self.root.is_relative_to(snapshot)
            or any(character in str(snapshot) for character in ',"\r\n')
            or not argv
            or not EXECUTABLE_NAME.fullmatch(argv[0])
        ):
            raise deny("Invalid isolated candidate verification scope.")
        _validate_tree(snapshot)
        return await self._container(argv, str(MOUNT), snapshot=snapshot)

    async def run_isolated_probe(self, snapshot: Path, probe: Path, payload: str) -> Observation:
        """Controller-only entry point. Tool calls cannot select these mounts or argv."""
        for path in (snapshot, probe):
            if (
                path.is_relative_to(self.root)
                or self.root.is_relative_to(path)
                or any(character in str(path) for character in ',"\r\n')
            ):
                raise deny("Verifier mounts must be separate from the agent workspace.")
            check_entry(path)
        _validate_tree(snapshot)
        argv = ("/usr/local/bin/python", "-I", "-S", "-B", "/verifier/probe.py", payload)
        return await self._container(argv, str(MOUNT), snapshot=snapshot, probe=probe)

    async def _container(
        self,
        argv: tuple[str, ...],
        in_container: str,
        *,
        snapshot: Path | None = None,
        probe: Path | None = None,
    ) -> Observation:
        name = f"bea-{uuid4().hex}"
        started = monotonic()
        with TemporaryDirectory(prefix="bea-docker-") as config:
            try:
                created = await self._docker(
                    config,
                    self._create_args(name, in_container, argv, snapshot=snapshot, probe=probe),
                    15,
                )
                if not created.success:
                    raise ExecutionError(f"Docker could not create the sandbox: {created.stderr}")
                result = await self._docker(
                    config,
                    ("start", "--attach", name),
                    self.context.policy.timeout_seconds,
                )
            finally:
                # Removing the named container kills its PID namespace, even after CLI timeout.
                await self._remove(config, name)
        if result.failure == Failure.TIMEOUT:
            result.exit_code = None
        sandbox_id = created.stdout.strip() or name
        return self.context.observe(result, "container", started, in_container, sandbox_id)
