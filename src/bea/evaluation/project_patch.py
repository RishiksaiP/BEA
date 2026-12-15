"""Produce a Git patch from independently replayed project snapshots."""

import hashlib
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from bea.evaluation.project_candidate import replay_project


async def export_project_patch(manifest: Path, archive: Path, output: Path) -> str:
    output = output.resolve()
    if output.is_relative_to(archive.resolve()) or output == manifest.resolve():
        raise ValueError("Keep patch output outside the review archive and oracle manifest.")
    if output.exists():
        raise FileExistsError("Choose a new patch output file.")
    git = shutil.which("git")
    if git is None:
        raise ValueError("Git is required to export a project patch.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        workspace = Path(temporary)
        fresh = workspace / "replayed"
        review = await replay_project(manifest, archive, fresh)
        if review.status != "review_required":
            raise ValueError("Patch export requires a candidate that passed fresh replay.")
        before, after, applied = (workspace / label for label in ("before", "after", "applied"))
        for folder in (before, after, applied):
            folder.mkdir()
        for name in review.changed_files:
            original = (fresh / "baseline" / name).read_bytes()
            (before / name).write_bytes(original)
            (applied / name).write_bytes(original)
            (after / name).write_bytes((fresh / "candidate" / name).read_bytes())
        env = {
            key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")
        }
        env.update(
            GIT_CONFIG_NOSYSTEM="1",
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_CEILING_DIRECTORIES=str(workspace.parent),
        )
        try:
            diff = subprocess.run(
                [
                    git,
                    "diff",
                    "--no-index",
                    "--binary",
                    "--no-ext-diff",
                    "--no-textconv",
                    "--src-prefix=a/",
                    "--dst-prefix=b/",
                    "--",
                    "before",
                    "after",
                ],
                cwd=workspace,
                env=env,
                capture_output=True,
                timeout=15,
            )
            if diff.returncode != 1 or not diff.stdout:
                raise ValueError("Git did not generate a patch for the reviewed changes.")
            patch = workspace / "candidate.patch"
            patch.write_bytes(diff.stdout)
            subprocess.run(
                [git, "apply", "-p2", "--whitespace=nowarn", str(patch)],
                cwd=applied,
                env=env,
                capture_output=True,
                check=True,
                timeout=15,
            )
        except subprocess.SubprocessError as error:
            raise ValueError(
                "Git could not verify the patch against the archived baseline."
            ) from error
        if {item.name for item in applied.iterdir()} != set(review.changed_files) or any(
            (applied / name).read_bytes() != (after / name).read_bytes()
            for name in review.changed_files
        ):
            raise ValueError("Applying the patch did not reproduce the verified source bytes.")
        with output.open("xb") as stream:
            stream.write(diff.stdout)
        return hashlib.sha256(diff.stdout).hexdigest()
