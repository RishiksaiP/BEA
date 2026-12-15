"""Read-only Python security review using a trusted local Ruff executable."""

import hashlib
import json
import subprocess
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from tokenize import detect_encoding

from pydantic import BaseModel, Field

from bea.core.contracts import SourceSpan
from bea.evaluation.source_candidate import _read_artifact
from bea.execution.base import ExecutionError
from bea.execution.workspace import check_entry
from bea.repository_map import map_python_sources
from bea.static_review import review_tls

REMEDIATION = {
    "S202": "For external archives, use an explicit data filter where supported.",
    "S303": "Use SHA-256 or a stronger digest where collision resistance matters.",
    "S324": "Replace the weak digest with SHA-256 or a stronger suitable algorithm.",
    "S501": "Enable certificate verification and configure the appropriate trust store.",
    "S505": "Use a key size that meets the applicable cryptographic policy.",
    "S506": "Use yaml.safe_load for data from untrusted sources.",
    "S507": "Load trusted SSH host keys and use Paramiko RejectPolicy for unknown keys.",
    "S602": "Use an argument sequence without a shell when shell features are unnecessary.",
}


class Location(BaseModel):
    row: int = Field(ge=1)
    column: int = Field(ge=1)


class Diagnostic(BaseModel):
    code: str | None
    filename: str
    message: str
    location: Location
    end_location: Location


def corroborate_source_span(workspace: Path, span: SourceSpan) -> bool:
    """Verify a reported quote against the exact authorized source revision."""
    from bea.execution.workspace import _relative_path

    check_entry(workspace)
    path = workspace.resolve(strict=True)
    for component in _relative_path(span.path).parts:
        path /= component
        check_entry(path)
    raw = _read_artifact(path, 256 * 1024)
    if (
        span.quote is None
        or hashlib.sha256(raw).hexdigest() != span.sha256
        or not 0 <= span.start_byte < span.end_byte <= len(raw)
    ):
        return False
    quote = raw[span.start_byte : span.end_byte]
    return (
        quote == span.quote.encode("utf-8")
        and span.start_line == raw[: span.start_byte].count(b"\n") + 1
        and span.end_line == raw[: span.end_byte - 1].count(b"\n") + 1
    )


def audit_python_workspace(workspace: Path, directory: str, ruff: Path) -> dict[str, object]:
    """Scan only copied Python source bytes, with no project config or imports."""
    check_entry(workspace)
    inventory = map_python_sources(workspace, directory)
    root = workspace.resolve(strict=True)
    executable = ruff.resolve(strict=True)
    if executable.name.casefold() not in ("ruff", "ruff.exe") or not executable.is_file():
        raise ValueError("Select an operator-trusted Ruff executable.")
    if executable.is_relative_to(root):
        raise ValueError("Keep the trusted analyzer outside the reviewed workspace.")
    sources: dict[str, bytes] = {}
    skipped: dict[str, str] = {}
    for file in inventory.files:
        try:
            path = root
            for component in Path(file.path).parts:
                path /= component
                check_entry(path)
            sources[file.path] = _read_artifact(path, 32768)
        except (ExecutionError, OSError, ValueError) as error:
            skipped[file.path] = str(error)

    version = subprocess.run(
        [str(executable), "--version"], capture_output=True, check=True, timeout=5, text=True
    ).stdout.strip()
    findings = []
    verified_settings = []
    diagnostics = []
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in sources.items()}
    with TemporaryDirectory(prefix="bea-ruff-review-") as folder:
        snapshot = Path(folder).resolve()
        aliases: dict[Path, str] = {}
        for index, (name, data) in enumerate(sources.items()):
            path = snapshot / f"source_{index}.py"
            path.write_bytes(data)
            aliases[path] = name
            try:
                tls = review_tls(path)
                for finding in tls.findings:
                    verified_settings.append(
                        {
                            "status": "verified_configuration",
                            "api": finding.api,
                            "rule": finding.rule,
                            "remediation": finding.remediation,
                            "evidence": finding.evidence.model_copy(
                                update={"path": name}
                            ).model_dump(),
                        }
                    )
                if tls.truncated:
                    skipped[name] = "Verified TLS settings exceeded the finding limit."
            except (ValueError, SyntaxError, RecursionError) as error:
                skipped[name] = str(error)
        if aliases:
            output = snapshot / "diagnostics.json"
            with output.open("xb") as stream:
                result = subprocess.run(
                    [
                        str(executable),
                        "check",
                        "--isolated",
                        "--no-cache",
                        "--ignore-noqa",
                        "--output-format",
                        "json",
                        "--select",
                        ",".join(REMEDIATION),
                        *(str(path) for path in aliases),
                    ],
                    cwd=snapshot,
                    stdout=stream,
                    stderr=subprocess.PIPE,
                    timeout=20,
                )
            if result.returncode not in (0, 1):
                raise ValueError(f"Ruff could not analyze the source (exit {result.returncode}).")
            for item in json.loads(_read_artifact(output, 2 * 1024 * 1024)):
                diagnostic = Diagnostic.model_validate(item)
                reported = aliases.get(Path(diagnostic.filename))
                if reported is None:
                    raise ValueError("Ruff reported a path outside the source snapshot.")
                if diagnostic.code not in REMEDIATION:
                    diagnostics.append({"path": reported, "message": diagnostic.message})
                    continue
                raw = sources[reported]
                encoding, _ = detect_encoding(BytesIO(raw).readline)
                if encoding not in ("utf-8", "utf-8-sig"):
                    skipped[reported] = "Exact evidence requires UTF-8 source."
                    continue
                lines = raw.decode(encoding).splitlines(keepends=True)
                start, end = diagnostic.location, diagnostic.end_location
                if not 1 <= start.row <= end.row <= len(lines):
                    raise ValueError("Ruff returned a source range outside the snapshot.")
                before = "".join(lines[: start.row - 1]) + lines[start.row - 1][: start.column - 1]
                through = "".join(lines[: end.row - 1]) + lines[end.row - 1][: end.column - 1]
                bom = 3 if raw.startswith(b"\xef\xbb\xbf") else 0
                start_byte = bom + len(before.encode("utf-8"))
                end_byte = bom + len(through.encode("utf-8"))
                if not start_byte < end_byte <= len(raw):
                    raise ValueError("Ruff returned an invalid evidence span.")
                findings.append(
                    {
                        "rule": diagnostic.code,
                        "status": "potential",
                        "message": diagnostic.message,
                        "evidence": SourceSpan(
                            path=reported,
                            sha256=hashes[reported],
                            start_line=start.row,
                            end_line=end.row,
                            start_byte=start_byte,
                            end_byte=end_byte,
                            quote=raw[start_byte:end_byte].decode("utf-8"),
                        ).model_dump(),
                        "remediation": REMEDIATION[diagnostic.code],
                    }
                )
    return {
        "analyzer": version,
        "rules": list(REMEDIATION),
        "source_sha256": hashes,
        "partial": inventory.partial or bool(skipped or diagnostics),
        "skipped": skipped,
        "diagnostics": diagnostics,
        "findings": findings,
        "verified_settings": verified_settings,
    }
