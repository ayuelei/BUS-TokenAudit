from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from peft import LoraConfig, get_peft_model
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, get_linear_schedule_with_warmup

from src.buscot_data import balanced_limit, read_manifest


PROMPT = """You are reviewing one breast ultrasound image. Decide whether the lesion is benign or malignant.
Use 0 for benign and 1 for malignant. Return exactly one tag: <answer>0</answer> or <answer>1</answer>."""


def class_token_ids(processor: AutoProcessor) -> tuple[int, int]:
    ids = []
    for value in ("0", "1"):
        encoded = processor.tokenizer.encode(value, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f"expected a single token for {value!r}, got {encoded}")
        ids.append(encoded[0])
    return ids[0], ids[1]


def prepare_batch(
    rows: list[dict[str, str]], processor: AutoProcessor, device: torch.device
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    conversations = []
    prompts = []
    labels = []
    for row in rows:
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": row["image_path"]},
                {"type": "text", "text": PROMPT},
            ],
        }]
        conversations.append(messages)
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(prompt + "<answer>")
        labels.append(int(row["label"]))
    image_inputs, video_inputs = process_vision_info(conversations)
    inputs = processor(
        text=prompts,
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(device)
    return inputs, torch.tensor(labels, dtype=torch.long, device=device)


def class_logits(
    model: Qwen2_5_VLForConditionalGeneration,
    inputs: dict[str, torch.Tensor],
    token_ids: tuple[int, int],
) -> torch.Tensor:
    outputs = model(**inputs, use_cache=False)
    last_indices = inputs["attention_mask"].sum(dim=1) - 1
    batch_indices = torch.arange(inputs["input_ids"].shape[0], device=last_indices.device)
    return outputs.logits[batch_indices, last_indices][:, list(token_ids)].float()


def binary_auroc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    positive = probabilities[labels == 1]
    negative = probabilities[labels == 0]
    if not len(positive) or not len(negative):
        return float("nan")
    pairwise = positive[:, None] - negative[None, :]
    return float(((pairwise > 0).sum() + 0.5 * (pairwise == 0).sum()) / pairwise.size)


def classification_metrics(labels: list[int], probabilities: list[float]) -> dict:
    truth = np.asarray(labels, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    preds = (probs >= 0.5).astype(int)
    recalls = [float((preds[truth == label] == label).mean()) for label in (0, 1)]
    return {
        "n": len(labels),
        "loss": None,
        "accuracy": float((preds == truth).mean()),
        "balanced_accuracy": float(np.mean(recalls)),
        "auroc": binary_auroc(truth, probs),
        "predicted_malignant_rate": float(preds.mean()),
        "brier": float(np.mean((probs - truth) ** 2)),
        "mean_malignant_probability": float(probs.mean()),
    }


@torch.inference_mode()
def evaluate(
    model: Qwen2_5_VLForConditionalGeneration,
    processor: AutoProcessor,
    rows: list[dict[str, str]],
    token_ids: tuple[int, int],
    batch_size: int,
    device: torch.device,
) -> dict:
    model.eval()
    labels: list[int] = []
    probabilities: list[float] = []
    losses: list[float] = []
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start:start + batch_size]
        inputs, targets = prepare_batch(batch_rows, processor, device)
        logits = class_logits(model, inputs, token_ids)
        losses.append(float(F.cross_entropy(logits, targets).item()) * len(batch_rows))
        probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
        labels.extend(targets.cpu().tolist())
    metrics = classification_metrics(labels, probabilities)
    metrics["loss"] = sum(losses) / len(rows)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Classification-token LoRA baseline for BUS-CoT.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--train-manifest", type=Path, default=Path("manifests/buscot_lora_v1/train.csv"))
    parser.add_argument("--val-manifest", type=Path, default=Path("manifests/buscot_lora_v1/val.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qwen_lora_baseline"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--adapt-visual-merger", action="store_true")
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-val-samples", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--min-pixels", type=int, default=128 * 28 * 28)
    parser.add_argument("--max-pixels", type=int, default=256 * 28 * 28)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--no-save-adapter", action="store_true")
    parser.add_argument("--skip-initial-eval", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    train_rows = balanced_limit(read_manifest(args.train_manifest), args.max_train_samples, args.seed)
    val_rows = balanced_limit(read_manifest(args.val_manifest), args.max_val_samples, args.seed + 1)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(
        args.model,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        use_fast=False,
    )
    processor.tokenizer.padding_side = "right"
    token_ids = class_token_ids(processor)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=args.device,
    )
    model.config.use_cache = False
    target_modules = ["q_proj", "v_proj"]
    if args.adapt_visual_merger:
        target_modules.extend(["visual.merger.mlp.0", "visual.merger.mlp.2"])
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=2 * args.lora_rank,
        lora_dropout=0.05,
        bias="none",
        target_modules=target_modules,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    if not args.no_gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())

    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        weight_decay=0.01,
    )
    batches_per_epoch = math.ceil(len(train_rows) / args.batch_size)
    updates_per_epoch = math.ceil(batches_per_epoch / args.gradient_accumulation)
    planned_updates = updates_per_epoch * args.epochs
    if args.max_steps:
        planned_updates = min(planned_updates, args.max_steps)
    warmup_steps = round(planned_updates * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, planned_updates)

    initial_val = None
    if not args.skip_initial_eval:
        initial_val = evaluate(model, processor, val_rows, token_ids, args.batch_size, device)
        print(json.dumps({"initial_val": initial_val}, indent=2), flush=True)

    history = []
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    micro_step = 0
    started = time.time()
    stop = False
    for epoch in range(args.epochs):
        model.train()
        epoch_rows = list(train_rows)
        random.Random(args.seed + epoch).shuffle(epoch_rows)
        running_loss = 0.0
        running_examples = 0
        for start in range(0, len(epoch_rows), args.batch_size):
            batch_rows = epoch_rows[start:start + args.batch_size]
            inputs, targets = prepare_batch(batch_rows, processor, device)
            logits = class_logits(model, inputs, token_ids)
            loss = F.cross_entropy(logits, targets)
            (loss / args.gradient_accumulation).backward()
            running_loss += float(loss.item()) * len(batch_rows)
            running_examples += len(batch_rows)
            micro_step += 1
            final_micro_batch = start + args.batch_size >= len(epoch_rows)
            if micro_step % args.gradient_accumulation == 0 or final_micro_batch:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % args.log_every == 0 or global_step == 1:
                    print(
                        f"step={global_step}/{planned_updates} epoch={epoch + 1} "
                        f"train_loss={running_loss / running_examples:.4f} "
                        f"lr={scheduler.get_last_lr()[0]:.2e} "
                        f"cuda_gb={torch.cuda.max_memory_allocated(device) / 2**30:.2f}",
                        flush=True,
                    )
                if global_step >= planned_updates:
                    stop = True
                    break
        val_metrics = evaluate(model, processor, val_rows, token_ids, args.batch_size, device)
        entry = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "mean_train_loss": running_loss / running_examples,
            "val": val_metrics,
        }
        history.append(entry)
        print(json.dumps(entry, indent=2), flush=True)
        if stop:
            break

    if not args.no_save_adapter:
        model.save_pretrained(args.output_dir / "adapter")
    report = {
        "model": args.model,
        "model_commit": getattr(model.config, "_commit_hash", None),
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "peft_version": __import__("peft").__version__,
        "design": "patient-disjoint BUS-CoT US-only classification-token LoRA baseline",
        "prompt": PROMPT,
        "class_token_ids": {"benign_0": token_ids[0], "malignant_1": token_ids[1]},
        "train_images": len(train_rows),
        "val_images": len(val_rows),
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_fraction": trainable / total,
        "lora_target_modules": target_modules,
        "elapsed_seconds": round(time.time() - started, 2),
        "peak_cuda_gb": torch.cuda.max_memory_allocated(device) / 2**30,
        "initial_val": initial_val,
        "arguments": vars(args) | {
            "train_manifest": str(args.train_manifest),
            "val_manifest": str(args.val_manifest),
            "output_dir": str(args.output_dir),
        },
        "history": history,
    }
    (args.output_dir / "results.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({key: report[key] for key in (
        "train_images", "val_images", "trainable_parameters", "elapsed_seconds", "peak_cuda_gb"
    )}, indent=2))


if __name__ == "__main__":
    main()
