"""Options for requiring live isolation tests in release validation."""

import pytest

from bea.core.config import ExecutionConfig
from bea.execution.docker_cli import sandbox_status


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--require-docker", action="store_true", help="Fail if Docker tests cannot run."
    )


@pytest.fixture(scope="session")
def ready_docker(request: pytest.FixtureRequest) -> None:
    lines, ready = sandbox_status(ExecutionConfig().image)
    if not ready:
        reason = " | ".join(lines)
        if request.config.getoption("--require-docker"):
            pytest.exit(reason, returncode=pytest.ExitCode.USAGE_ERROR)
        pytest.skip(reason)
