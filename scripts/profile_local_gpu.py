"""Measure a fixed CUDA inference workload with the configured abliterated checkpoint."""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

from bea.core.config import load_config

PROMPT_TOKENS = 2048
DECODE_TOKENS = 64
MICROBATCHES = (128, 512)
REPETITIONS = 3


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True, help="Trusted llama-bench binary.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config, environ={})
    if config.model.provider != "llama" or config.model.model_file is None:
        parser.error("Select a local llama profile with pinned weights.")
    model = config.model.registered_model()
    weights = config.model.model_file.resolve(strict=True)
    model_hash = sha256(weights)
    if model_hash != model.inference_artifact.sha256:
        parser.error("The model weights do not match the registered artifact.")
    benchmark = args.benchmark.resolve(strict=True)
    if benchmark.name.casefold() not in ("llama-bench", "llama-bench.exe"):
        parser.error("Select the trusted llama-bench executable.")
    output: Path = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    command = [
        str(benchmark),
        "-m",
        str(weights),
        "-p",
        str(PROMPT_TOKENS),
        "-n",
        str(DECODE_TOKENS),
        "-b",
        str(PROMPT_TOKENS),
        "-ub",
        ",".join(map(str, MICROBATCHES)),
        "-ngl",
        "99",
        "-r",
        str(REPETITIONS),
        "-o",
        "json",
    ]
    manifest = {
        "command": command,
        "model": model.model_dump(mode="json"),
        "model_sha256": model_hash,
        "benchmark_sha256": sha256(benchmark),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")
    with (
        (output / "trials.json").open("xb") as stdout,
        (output / "runtime.log").open("xb") as stderr,
    ):
        subprocess.run(command, stdout=stdout, stderr=stderr, check=True, timeout=60)
    trials = json.loads((output / "trials.json").read_bytes())
    expected = {
        (batch, prompt, decode)
        for batch in MICROBATCHES
        for prompt, decode in ((PROMPT_TOKENS, 0), (0, DECODE_TOKENS))
    }
    observed = {(trial["n_ubatch"], trial["n_prompt"], trial["n_gen"]) for trial in trials}
    if (
        len(trials) != len(expected)
        or observed != expected
        or any(
            "CUDA" not in trial["backends"]
            or not trial["gpu_info"]
            or trial["n_batch"] != PROMPT_TOKENS
            or trial["n_gpu_layers"] != 99
            or Path(trial["model_filename"]).resolve() != weights
            or len(trial["samples_ts"]) != REPETITIONS
            or not math.isfinite(trial["avg_ts"])
            or trial["avg_ts"] <= 0
            for trial in trials
        )
    ):
        raise ValueError("The benchmark did not return the planned CUDA trials.")
    for trial in trials:
        workload = "prefill" if trial["n_prompt"] else "decode"
        print(f"microbatch {trial['n_ubatch']:>3}  {workload:<7}  {trial['avg_ts']:>8.2f} tok/s")


if __name__ == "__main__":
    main()
