"""Read-only candidate driver. Its output is untrusted data to the controller."""

import json
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

WORKSPACE = Path("/workspace")
ERROR_TYPES = (
    NameError,
    ModuleNotFoundError,
    ImportError,
    FileNotFoundError,
    TypeError,
    ValueError,
)


def unique_keys(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate JSON keys.")
    return result


def reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant {value}")


def collect(request: dict[str, Any]) -> list[Any]:
    entry = WORKSPACE / request["entry"]
    if request["function"] is None:
        value = json.loads(
            entry.read_text(encoding="utf-8"),
            object_pairs_hook=unique_keys,
            parse_constant=reject_constant,
        )
        return [value for _ in request["calls"]]
    # -I -S prevent implicit site initialization. Local imports are an explicit project dependency.
    sys.path.append(str(WORKSPACE))
    namespace = runpy.run_path(str(entry))
    function = namespace[request["function"]]
    return [function(*args, **kwargs) for args, kwargs in request["calls"]]


def worker() -> None:
    try:
        request = json.load(sys.stdin)
        serialize = json.dumps
        values = collect(request)
        reply = serialize({"kind": "values", "values": values}, allow_nan=False)
    except SyntaxError:
        reply = '{"kind":"syntax_error"}'
    except Exception as error:
        name = type(error).__name__ if type(error) in ERROR_TYPES else "Exception"
        reply = json.dumps({"kind": "candidate_error", "error": name})
    print(reply if len(reply) <= 4096 else "")


def main() -> None:
    if sys.argv[1] == "--worker":
        worker()
        return
    request = json.loads(sys.argv[1])
    batches = []
    for calls in request["batches"]:
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", __file__, "--worker"],
            input=json.dumps(
                {"entry": request["entry"], "function": request["function"], "calls": calls}
            ),
            env={"PATH": "/usr/local/bin:/usr/bin:/bin", "LC_ALL": "C.UTF-8"},
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            check=False,
        )
        batches.append(result.stdout if not result.stderr and result.returncode == 0 else "")
    print(json.dumps(batches))


if __name__ == "__main__":
    main()
