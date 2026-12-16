"""Train and measure bounded source-grounded adapters on BEA's pinned native checkpoint."""

import argparse
import hashlib
import importlib
import json
import math
import os
import random
from pathlib import Path
from time import perf_counter
from typing import Any

from p5_fit_router import load_admitted

BASE = "You are BEA. Answer the request using its supplied source records. Return one JSON object."
OPTIMIZED = (
    "Return JSON only. Use exactly one current record. If it is missing, ambiguous or invalid, "
    'return {"route":"clarify"}. Otherwise copy its record ID as source and full statement '
    "as quote. For a setting, route evidence with arguments {value,unit}. For stock, route "
    "allocation with arguments {total,width} and result {complete,leftover}; require nonnegative "
    "stock and positive width. For failures, route recovery with arguments {failure,remaining} "
    "and decision 'retry' only for timeout with attempts left, or 'stop' otherwise."
)
ADAPTER = {
    "task_type": "CAUSAL_LM",
    "r": 8,
    "lora_alpha": 16,
    "target_modules": ["q_proj", "v_proj"],
}


def emit(path: Path, row: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def checkpoint(path: Path) -> dict[str, Any]:
    identity: dict[str, Any] = json.loads((path / "bea-checkpoint.json").read_bytes())
    if identity["revision"] != "7d89db76029281fd8f3e6698a8e30738608105a9":
        raise ValueError("This experiment is sealed to the registered Huihui checkpoint revision.")
    for name, pin in identity["files"].items():
        if Path(name).name != name:
            raise ValueError("The snapshot must contain flat declared files.")
        file = path / name
        with file.open("rb") as stream:
            if (
                file.stat().st_size != pin["size"]
                or hashlib.file_digest(stream, "sha256").hexdigest() != pin["sha256"]
            ):
                raise ValueError(f"Checkpoint attestation failed for {name}.")
    return identity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("training", type=Path)
    parser.add_argument("validation_inputs", type=Path)
    parser.add_argument("held_inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, choices=(12, 24, 36), default=24)
    parser.add_argument("--alora-only", action="store_true")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    peft = importlib.import_module("peft")
    torch.manual_seed(167)
    args.output.mkdir(parents=True)
    root = args.output.resolve()
    snapshot = args.checkpoint.resolve(strict=True)
    identity = checkpoint(snapshot)
    admitted, grant = load_admitted(args.training, purpose="source-grounded-adapter-weights")
    train = list(admitted)
    random.Random(167).shuffle(train)
    if len(train) < args.steps or not torch.cuda.is_bf16_supported():
        raise ValueError("The bounded experiment requires a verified batch and CUDA BF16.")
    held = json.loads(args.held_inputs.read_bytes())
    validation = json.loads(args.validation_inputs.read_bytes())
    if any(set(request) != {"text", "id"} for request in held + validation):
        raise ValueError("Model inputs must not contain protected outputs.")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(snapshot), local_files_only=True, trust_remote_code=False
    )
    quant = transformers.BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    started = perf_counter()
    base = transformers.AutoModelForCausalLM.from_pretrained(
        str(snapshot),
        local_files_only=True,
        trust_remote_code=False,
        device_map={"": 0},
        quantization_config=quant,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    print(f"Attested NF4 model ready in {perf_counter() - started:.2f} s", flush=True)

    def input_ids(text: str, prompt: str) -> list[int]:
        result: list[int] = tokenizer.apply_chat_template(
            [{"role": "system", "content": prompt}, {"role": "user", "content": text}],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return result

    def decode(
        model: Any, arm: str, prompt: str, requests: list[dict[str, str]], split: str
    ) -> None:
        model.eval()
        torch.cuda.reset_peak_memory_stats()
        for index in range(0, len(requests), 4):
            batch = requests[index : index + 4]
            terms = [input_ids(example["text"], prompt) for example in batch]
            width = max(map(len, terms))
            pad = (
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id
            )
            inputs = torch.tensor(
                [[pad] * (width - len(row)) + row for row in terms], device="cuda"
            )
            attention = torch.tensor(
                [[0] * (width - len(row)) + [1] * len(row) for row in terms], device="cuda"
            )
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                began = perf_counter()
                tokens = model.generate(
                    input_ids=inputs,
                    attention_mask=attention,
                    do_sample=False,
                    max_new_tokens=160,
                    use_cache=True,
                    pad_token_id=pad,
                )
                seconds = perf_counter() - began
            for position, example in enumerate(batch):
                suffix = tokens[position, width:]
                emit(
                    root / "predictions.jsonl",
                    {
                        "arm": arm,
                        "split": split,
                        "id": example["id"],
                        "batch_seconds": seconds,
                        "batch_size": len(batch),
                        "seconds": seconds / len(batch),
                        "tokens": int(suffix.ne(pad).sum().item()),
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "output": tokenizer.decode(suffix, skip_special_tokens=True),
                    },
                )
        print(f"Recorded {arm} predictions on {split} ({len(requests)})", flush=True)

    def predict(
        model: Any, arm: str, prompt: str, requests: list[dict[str, str]], split: str
    ) -> None:
        checkpointing = model.is_gradient_checkpointing
        if checkpointing:
            model.gradient_checkpointing_disable()
        try:
            decode(model, arm, prompt, requests, split)
        finally:
            if checkpointing:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )

    base = peft.prepare_model_for_kbit_training(
        base,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    # Keep the large frozen embedding/language-head tables in their original precision.
    base.get_input_embeddings().to(dtype=torch.bfloat16)
    base.get_output_embeddings().to(dtype=torch.bfloat16)
    invocation = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    if not invocation:
        raise ValueError("The pinned tokenizer did not produce an aLoRA activation sequence.")
    first = peft.LoraConfig(**ADAPTER)
    model = peft.get_peft_model(base, first, adapter_name="grounded")
    model.add_adapter("triggered", peft.LoraConfig(**ADAPTER, alora_invocation_tokens=invocation))
    # Use the same frozen tensor precision with both adapters disabled.
    if not args.alora_only:
        with model.disable_adapter():
            predict(model, "base", BASE, held, "sealed_evaluation")
            predict(model, "prompt", OPTIMIZED, held, "sealed_evaluation")
    manifests = []
    for name, internal in (("lora", "grounded"), ("alora", "triggered")):
        if args.alora_only and name == "lora":
            continue
        model.set_adapter(internal)
        model.train()
        variables = [param for param in model.parameters() if param.requires_grad]
        if not variables or any(
            ".lora_" not in key or f".{internal}." not in key
            for key, value in model.named_parameters()
            if value.requires_grad
        ):
            raise ValueError("The optimizer scope must be the selected experimental adapter.")
        optim = torch.optim.AdamW(variables, lr=0.0002)
        training_seconds = 0.0
        peak = 0
        for step, row in enumerate(train[: args.steps], 1):
            model.train()
            terms = input_ids(row["text"], OPTIMIZED)
            label = tokenizer.encode(
                json.dumps(row["target"], separators=(",", ":"), ensure_ascii=False),
                add_special_tokens=False,
            ) + [tokenizer.eos_token_id]
            if len(terms) + len(label) > 768:
                raise ValueError("A record exceeded the sealed sequence budget.")
            if name == "alora" and not any(
                terms[i : i + len(invocation)] == invocation for i in range(len(terms))
            ):
                raise ValueError("The training example has no authorized activation boundary.")
            x = torch.tensor([terms + label], device="cuda")
            y = torch.tensor([[-100] * len(terms) + label], device="cuda")
            torch.cuda.reset_peak_memory_stats()
            began = perf_counter()
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(
                    input_ids=x, attention_mask=torch.ones_like(x), labels=y, use_cache=False
                ).loss
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(variables, 1.0).item()
            if not math.isfinite(loss.item()) or not math.isfinite(norm) or norm <= 0:
                raise ValueError(f"The {name} training step had an invalid gradient.")
            optim.step()
            seconds = perf_counter() - began
            allocated = torch.cuda.max_memory_allocated()
            peak = max(peak, allocated)
            training_seconds += seconds
            emit(
                root / "steps.jsonl",
                {
                    "adapter": name,
                    "step": step,
                    "loss": loss.item(),
                    "gradient": norm,
                    "seconds": seconds,
                    "sequence_tokens": x.shape[1],
                    "peak_allocated_bytes": allocated,
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "id": row["id"],
                },
            )
            if step in (12, args.steps):
                predict(model, f"{name}-{step}", OPTIMIZED, validation, "validation")
        model.save_pretrained(str(root / name), selected_adapters=[internal])
        family = root / name / internal
        hashes = {}
        for filename in ("adapter_model.safetensors", "adapter_config.json"):
            with (family / filename).open("rb") as stream:
                hashes[filename] = hashlib.file_digest(stream, "sha256").hexdigest()
        manifests.append(
            {
                "adapter": name,
                "directory": str(family),
                "base": identity,
                "grant": grant,
                "adapter_files": hashes,
                "training_ids": [row["id"] for row in train[: args.steps]],
                "config": ADAPTER,
                "activation_tokens": invocation if name == "alora" else None,
                "training_seconds": training_seconds,
                "peak_allocated_bytes": peak,
                "optimizer": "AdamW",
                "learning_rate": 0.0002,
                "steps": args.steps,
                "deployment": "experimental",
            }
        )
        (root / "adapters.json").write_text(json.dumps(manifests, indent=2), "utf-8")
        del optim
        predict(model, name, OPTIMIZED, held, "sealed_evaluation")


if __name__ == "__main__":
    main()
