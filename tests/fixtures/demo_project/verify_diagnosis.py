import json
from pathlib import Path

expected = {
    "path": "calculator.py",
    "function": "add",
    "observed_operator": "-",
    "expected_operator": "+",
}

try:
    diagnosis = json.loads(Path("diagnosis.json").read_text(encoding="utf-8"))
except (OSError, ValueError) as error:
    raise SystemExit(f"Diagnosis unavailable: {error}") from error
if diagnosis != expected:
    raise SystemExit("The diagnosis does not match the failing function and operators.")
print("Verified that calculator.add subtracts where the tests require addition.")
