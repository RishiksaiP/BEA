"""Plot the archived numerical results without rerunning the experiments."""

import argparse
import json
from importlib import import_module
from pathlib import Path
from statistics import median

RESULTS = Path(__file__).resolve().parents[1] / "docs" / "benchmark-results"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plt = import_module("matplotlib.pyplot")

    attention = json.loads((RESULTS / "grouped-attention.json").read_text(encoding="utf-8"))
    selected = [row for row in attention["trials"] if row["seed"] == 42 and row["kv_heads"] == 2]
    selected.sort(key=lambda row: row["context"])
    cuda = json.loads((RESULTS / "cuda-vector.json").read_text(encoding="utf-8"))
    timing = sorted(cuda["trials"], key=lambda row: row["elements"])

    figure, (payload, latency) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    length = [row["context"] for row in selected]
    payload.plot(
        length,
        [row["dense_payload_bytes"] / 1024 for row in selected],
        marker="o",
        label="Expanded reference",
    )
    payload.plot(
        length,
        [row["grouped_payload_bytes"] / 1024 for row in selected],
        marker="o",
        label="Two shared KV heads",
    )
    payload.set(title="Attention K/V payload", xlabel="Sequence length", ylabel="Payload (KiB)")
    payload.annotate("256 KiB", (256, 256), xytext=(-55, -12), textcoords="offset points")
    payload.annotate("64 KiB", (256, 64), xytext=(-48, 8), textcoords="offset points")

    elements = [row["elements"] / 1_000_000 for row in timing]
    for method, label in (("cublas_saxpy", "cuBLAS SAXPY"), ("ptx_add", "Driver-JIT PTX")):
        per_launch_us = [median(row["samples_ms"][method]) * 1000 for row in timing]
        latency.plot(elements, per_launch_us, marker="o", label=label)
    latency.xaxis.set_major_formatter("{x:g}")
    latency.set(
        title="FP32 vector add on RTX 5070 Ti",
        xlabel="Elements (millions)",
        ylabel="Median GPU time per launch (µs)",
    )
    for axes in (payload, latency):
        axes.set_ylim(bottom=0)
        axes.grid(axis="y", alpha=0.2)
        axes.legend(frameon=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=170)


if __name__ == "__main__":
    main()
