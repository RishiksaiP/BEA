"""Check grouped-query attention against an expanded dense reference on synthetic inputs."""

import argparse
import hashlib
import json
import math
import platform
from array import array
from pathlib import Path
from random import Random

QUERY_HEADS = 8
HEAD_WIDTH = 16
TOLERANCE = 1e-12


def dense(query: list[float], keys: array[float], values: array[float]) -> list[float]:
    scores = [
        math.fsum(q * k for q, k in zip(query, keys[i : i + HEAD_WIDTH], strict=True))
        / math.sqrt(HEAD_WIDTH)
        for i in range(0, len(keys), HEAD_WIDTH)
    ]
    peak = max(scores)
    weights = [math.exp(score - peak) for score in scores]
    normalizer = math.fsum(weights)
    return [
        math.fsum(weight * values[i * HEAD_WIDTH + j] for i, weight in enumerate(weights))
        / normalizer
        for j in range(HEAD_WIDTH)
    ]


def grouped(query: list[float], keys: array[float], values: array[float]) -> list[float]:
    peak = -math.inf
    normalizer = 0.0
    totals = [0.0] * HEAD_WIDTH
    for i in range(0, len(keys), HEAD_WIDTH):
        score = sum(query[j] * keys[i + j] for j in range(HEAD_WIDTH)) / math.sqrt(HEAD_WIDTH)
        new_peak = max(peak, score)
        old_factor, new_factor = math.exp(peak - new_peak), math.exp(score - new_peak)
        normalizer = normalizer * old_factor + new_factor
        totals = [total * old_factor + values[i + j] * new_factor for j, total in enumerate(totals)]
        peak = new_peak
    return [total / normalizer for total in totals]


def trial(seed: int, context: int, kv_heads: int) -> dict[str, int | float]:
    rng = Random(seed)
    shape = context * HEAD_WIDTH
    keys = [array("f", (rng.uniform(-4, 4) for _ in range(shape))) for _ in range(kv_heads)]
    values = [array("f", (rng.uniform(-4, 4) for _ in range(shape))) for _ in range(kv_heads)]
    heads_per_group = QUERY_HEADS // kv_heads
    dense_keys = [array("f", keys[head // heads_per_group]) for head in range(QUERY_HEADS)]
    dense_values = [array("f", values[head // heads_per_group]) for head in range(QUERY_HEADS)]
    max_error = 0.0
    for head in range(QUERY_HEADS):
        query = [rng.uniform(-4, 4) for _ in range(HEAD_WIDTH)]
        group = head // heads_per_group
        reference = dense(query, dense_keys[head], dense_values[head])
        result = grouped(query, keys[group], values[group])
        max_error = max(max_error, *(abs(a - b) for a, b in zip(reference, result, strict=True)))
    return {
        "seed": seed,
        "context": context,
        "kv_heads": kv_heads,
        "dense_payload_bytes": sum(len(head) * head.itemsize for head in dense_keys + dense_values),
        "grouped_payload_bytes": sum(len(head) * head.itemsize for head in keys + values),
        "max_absolute_error": max_error,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        trial(seed, context, heads)
        for seed in (42, 43, 44)
        for context in (1, 8, 64, 256)
        for heads in (1, 2, 4, 8)
    ]
    maximum = max(row["max_absolute_error"] for row in rows)
    passed = math.isfinite(maximum) and maximum <= TOLERANCE
    report = {
        "reference": "https://aclanthology.org/2023.emnlp-main.298/",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "query_heads": QUERY_HEADS,
        "head_width": HEAD_WIDTH,
        "tolerance": TOLERANCE,
        "max_absolute_error": maximum,
        "passed": passed,
        "trials": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{len(rows)} trials, maximum absolute error {maximum:.3g}")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
