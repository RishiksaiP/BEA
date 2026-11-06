"""Atomic JSON checkpoints, with a replaceable storage interface."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Protocol

from bea.trajectories.models import Trajectory


class TrajectoryStorage(Protocol):
    def save(self, trajectory: Trajectory) -> Path: ...

    def load(self, path: Path) -> Trajectory: ...


class JsonStorage:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def save(self, trajectory: Trajectory) -> Path:
        directory = self.directory / trajectory.started_at.date().isoformat()
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{trajectory.trajectory_id}.json"
        with NamedTemporaryFile(dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(trajectory.model_dump_json(indent=2).encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        return target

    def load(self, path: Path) -> Trajectory:
        return Trajectory.model_validate_json(path.read_bytes())
