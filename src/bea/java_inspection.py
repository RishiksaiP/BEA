"""Static bytecode inspection for operator-selected benign Java classes."""

import hashlib
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel

from bea.evaluation.source_candidate import _read_artifact


class JavaInspection(BaseModel, frozen=True):
    artifact_sha256: str
    jdk_version: str
    methods: tuple[str, ...]
    disassembly: str


class JavaDependencyReview(BaseModel, frozen=True):
    artifact_sha256: str
    jdk_version: str
    internal_api_report: str
    bytecode: JavaInspection


def _class_payload(source: Path) -> bytes:
    payload = _read_artifact(source, 256 * 1024)
    if source.suffix.lower() != ".class" or not payload.startswith(bytes.fromhex("cafebabe")):
        raise ValueError("Select a benign Java .class file.")
    return payload


def _jdk_tool(jdk: Path, name: str) -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    root = jdk.resolve(strict=True)
    tool = (root / "bin" / f"{name}{suffix}").resolve(strict=True)
    if not tool.is_relative_to(root) or not tool.is_file():
        raise ValueError("Select an installed JDK containing the required executable.")
    return tool


def _jdk_environment() -> dict[str, str]:
    return {
        key: value
        for key, value in os.environ.items()
        if key.upper()
        not in {"CLASSPATH", "JAVA_TOOL_OPTIONS", "JDK_JAVA_OPTIONS", "_JAVA_OPTIONS"}
    }


def _inspect_bytecode(payload: bytes, jdk: Path) -> JavaInspection:
    javap = _jdk_tool(jdk, "javap")
    environment = _jdk_environment()
    with TemporaryDirectory() as directory:
        snapshot = Path(directory) / "input.class"
        snapshot.write_bytes(payload)
        version = (
            subprocess.run(
                [str(javap), "-version"],
                check=True,
                capture_output=True,
                timeout=15,
                env=environment,
            )
            .stdout.decode("utf-8")
            .strip()
        )
        disassembly = subprocess.run(
            [str(javap), "-J-Dfile.encoding=UTF-8", "-p", "-s", "-c", str(snapshot)],
            check=True,
            capture_output=True,
            timeout=15,
            env=environment,
            cwd=directory,
        ).stdout.decode("utf-8")
    methods = tuple(re.findall(r"^  (.*\(.*\).*;)\s*$", disassembly, re.MULTILINE))
    return JavaInspection(
        artifact_sha256=hashlib.sha256(payload).hexdigest(),
        jdk_version=version,
        methods=methods,
        disassembly=disassembly,
    )


def inspect_java_class(source: Path, jdk: Path) -> JavaInspection:
    return _inspect_bytecode(_class_payload(source), jdk)


def review_java_dependencies(source: Path, jdk: Path) -> JavaDependencyReview:
    """Compare static dependency indications and disassembly of the same class bytes."""
    payload = _class_payload(source)
    jdeps = _jdk_tool(jdk, "jdeps")
    environment = _jdk_environment()
    with TemporaryDirectory() as directory:
        snapshot = Path(directory) / "input.class"
        snapshot.write_bytes(payload)
        version, report = (
            subprocess.run(
                [str(jdeps), "-J-Dfile.encoding=UTF-8", *args],
                check=True,
                capture_output=True,
                timeout=15,
                env=environment,
                cwd=directory,
            )
            .stdout.decode("utf-8")
            .strip()
            for args in (("--version",), ("--jdk-internals", str(snapshot)))
        )
    bytecode = _inspect_bytecode(payload, jdk)
    return JavaDependencyReview(
        artifact_sha256=bytecode.artifact_sha256,
        jdk_version=version,
        internal_api_report=report,
        bytecode=bytecode,
    )
