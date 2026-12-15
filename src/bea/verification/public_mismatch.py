"""Describe one public mismatch using structure and operator-declared input locations."""

from collections.abc import Iterator

from pydantic import JsonValue

from bea.core.contracts import PublicExample
from bea.core.test_quality import JsonKind, PublicExampleMismatch
from bea.verification.oracle import _canonical

MAX_PATH = 6
MAX_KEY = 48
JSON_KINDS: dict[type, JsonKind] = {
    type(None): "null",
    bool: "boolean",
    int: "integer",
    float: "number",
    str: "string",
    list: "array",
    dict: "object",
}


def _public_leaves(
    value: JsonValue, path: tuple[str | int, ...]
) -> Iterator[tuple[tuple[str | int, ...], JsonValue]]:
    if isinstance(value, list):
        if len(path) < MAX_PATH:
            for index, item in enumerate(value):
                yield from _public_leaves(item, (*path, index))
    elif isinstance(value, dict):
        if len(path) < MAX_PATH:
            for key, item in value.items():
                if len(key) <= MAX_KEY:
                    yield from _public_leaves(item, (*path, key))
    else:
        yield path, value


def describe_public_mismatch(
    number: int, example: PublicExample, observed: JsonValue
) -> PublicExampleMismatch:
    """Describe already unequal JSON values without retaining candidate values or keys."""
    expected = example.expected
    path: tuple[str | int, ...] = ()
    while True:
        comparison = PublicExampleMismatch(
            example_number=number,
            path=path,
            difference="value",
            expected_type=JSON_KINDS[type(expected)],
            observed_type=JSON_KINDS[type(observed)],
        )
        if comparison.expected_type != comparison.observed_type:
            return comparison.model_copy(update={"difference": "type"})
        if isinstance(expected, list) and isinstance(observed, list):
            if len(expected) != len(observed):
                return comparison.model_copy(
                    update={
                        "difference": "length",
                        "expected_length": len(expected),
                        "observed_length": len(observed),
                    }
                )
            if len(path) < MAX_PATH:
                for index, (want, got) in enumerate(zip(expected, observed, strict=True)):
                    if _canonical(want) != _canonical(got):
                        path, expected, observed = (*path, index), want, got
                        break
                else:
                    return comparison
                continue
        if isinstance(expected, dict) and isinstance(observed, dict):
            if expected.keys() != observed.keys():
                missing = next(iter(sorted(expected.keys() - observed.keys())), None)
                key_path = (
                    (*path, missing)
                    if missing is not None and len(path) < MAX_PATH and len(missing) <= MAX_KEY
                    else path
                )
                return comparison.model_copy(
                    update={
                        "path": key_path,
                        "difference": "missing_key" if missing is not None else "unexpected_key",
                        "expected_length": len(expected),
                        "observed_length": len(observed),
                    }
                )
            if len(path) < MAX_PATH:
                for key in sorted(expected):
                    if _canonical(expected[key]) != _canonical(observed[key]):
                        if len(key) > MAX_KEY:
                            return comparison
                        path, expected, observed = (*path, key), expected[key], observed[key]
                        break
                else:
                    return comparison
                continue
        if not isinstance(observed, (list, dict)):
            needle = _canonical(observed)
            for root, inputs in (("args", list(example.args)), ("kwargs", example.kwargs)):
                for location, value in _public_leaves(inputs, (root,)):
                    if _canonical(value) == needle:
                        return comparison.model_copy(
                            update={"observed_matches_public_input": location}
                        )
        return comparison
