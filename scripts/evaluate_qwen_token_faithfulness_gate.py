from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from src.bus_faithbench import (
    aligned_probabilities,
    binary_metrics,
    intervention_metrics,
    stratified_bootstrap_mean_interval,
)
from src.lesion_grounding import read_rows
from src.qwen_token_faithfulness import (
    insert_visual_tokens,
    qwen_token_masks,
    replace_visual_tokens,
)


PROMPT = """You are reviewing one breast ultrasound image. Decide whether the lesion is benign or malignant.
Use 0 for benign and 1 for malignant. Return exactly one tag: <answer>0</answer> or <answer>1</answer>."""
CONDITIONS = (
    "original",
    "lesion_mean",
    "control_mean",
    "lesion_zero",
    "control_zero",
)


def class_token_ids(processor: AutoProcessor) -> tuple[int, int]:
    values = []
    for label in ("0", "1"):
        encoded = processor.tokenizer.encode(label, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f"expected one token for {label}, got {encoded}")
        values.append(encoded[0])
    return values[0], values[1]


def prepare_row(
    row: dict[str, str], processor: AutoProcessor, device: torch.device
) -> dict[str, torch.Tensor]:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": row["image_path"]},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    return processor(
        text=[prompt + "<answer>"],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(device)


def selected_visual_embeddings(
    image_embeds: torch.Tensor,
    lesion: torch.Tensor,
    control: torch.Tensor,
) -> dict[str, torch.Tensor]:
    return {
        "original": image_embeds,
        "lesion_mean": replace_visual_tokens(image_embeds, lesion, "mean"),
        "control_mean": replace_visual_tokens(image_embeds, control, "mean"),
        "lesion_zero": replace_visual_tokens(image_embeds, lesion, "zero"),
        "control_zero": replace_visual_tokens(image_embeds, control, "zero"),
    }


@torch.inference_mode()
def score_row(
    model: PeftModel,
    processor: AutoProcessor,
    row: dict[str, str],
    eligible: bool,
    token_ids: tuple[int, int],
    device: torch.device,
    check_equivalence: bool,
) -> tuple[dict[str, float], float | None, dict[str, int]]:
    inputs = prepare_row(row, processor, device)
    base = model.get_base_model()
    pixel_values = inputs["pixel_values"].type(base.visual.dtype)
    grid = inputs["image_grid_thw"]
    image_embeds = base.visual(pixel_values, grid_thw=grid)
    visual_count = int(grid[0].prod().item() // 4)
    if len(image_embeds) != visual_count:
        raise ValueError("unexpected post-merger visual-token count")

    grid_values = [int(value) for value in grid[0].tolist()]
    if eligible:
        lesion_array, control_array = qwen_token_masks(
            Path(row["mask_path"]), grid_values
        )
        lesion = torch.from_numpy(lesion_array.reshape(-1)).to(device)
        control = torch.from_numpy(control_array.reshape(-1)).to(device)
        conditions = selected_visual_embeddings(
            image_embeds, lesion, control
        )
    else:
        lesion = control = None
        conditions = {"original": image_embeds}

    text_embeds = base.model.embed_tokens(inputs["input_ids"])
    condition_names = list(conditions)
    embedded_inputs = torch.cat(
        [
            insert_visual_tokens(
                text_embeds,
                inputs["input_ids"],
                base.config.image_token_id,
                conditions[name],
            )
            for name in condition_names
        ],
        dim=0,
    )
    repeats = len(condition_names)
    repeated_ids = inputs["input_ids"].repeat(repeats, 1)
    repeated_attention = inputs["attention_mask"].repeat(repeats, 1)
    repeated_grid = grid.repeat(repeats, 1)
    outputs = model(
        input_ids=repeated_ids,
        inputs_embeds=embedded_inputs,
        attention_mask=repeated_attention,
        image_grid_thw=repeated_grid,
        use_cache=False,
    )
    final_indices = repeated_attention.sum(dim=1) - 1
    batch_indices = torch.arange(repeats, device=device)
    logits = outputs.logits[batch_indices, final_indices][:, list(token_ids)].float()
    probabilities = torch.softmax(logits, dim=1)[:, 1].cpu().tolist()
    scores = dict(zip(condition_names, probabilities, strict=True))

    equivalence = None
    if check_equivalence:
        direct = model(**inputs, use_cache=False)
        direct_index = inputs["attention_mask"].sum(dim=1) - 1
        direct_logits = direct.logits[0, direct_index[0], list(token_ids)].float()
        reconstructed = model(
            input_ids=inputs["input_ids"],
            inputs_embeds=embedded_inputs[:1],
            attention_mask=inputs["attention_mask"],
            image_grid_thw=grid,
            use_cache=False,
        )
        reconstructed_logits = reconstructed.logits[
            0, direct_index[0], list(token_ids)
        ].float()
        equivalence = float(
            (direct_logits - reconstructed_logits).abs().max().item()
        )
    metadata = {
        "grid_t": grid_values[0],
        "grid_h": grid_values[1],
        "grid_w": grid_values[2],
        "visual_tokens": visual_count,
        "lesion_tokens": int(lesion.sum().item()) if lesion is not None else 0,
        "control_tokens": int(control.sum().item()) if control is not None else 0,
    }
    return scores, equivalence, metadata


def records_for_condition(rows: list[dict], condition: str) -> list[dict]:
    return [
        {
            "key": row["key"],
            "patient_id": row["patient_id"],
            "label": row["label"],
            "probability": row["probabilities"][condition],
        }
        for row in rows
    ]


def comparison_summary(
    original: list[dict], lesion: list[dict], control: list[dict]
) -> dict:
    first, lesion_values, labels = aligned_probabilities(original, lesion)
    _, control_values, _ = aligned_probabilities(original, control)
    gaps = np.abs(lesion_values - first) - np.abs(control_values - first)
    original_metrics = binary_metrics(labels.tolist(), first.tolist())
    lesion_metrics = binary_metrics(labels.tolist(), lesion_values.tolist())
    control_metrics = binary_metrics(labels.tolist(), control_values.tolist())
    return {
        "lesion_intervention": intervention_metrics(original, lesion),
        "control_intervention": intervention_metrics(original, control),
        "lesion_specificity_gap": float(gaps.mean()),
        "lesion_specificity_gap_ci95": stratified_bootstrap_mean_interval(
            gaps, labels
        ),
        "original_metrics": original_metrics,
        "lesion_metrics": lesion_metrics,
        "control_metrics": control_metrics,
        "differential_auroc_loss": control_metrics["auroc"]
        - lesion_metrics["auroc"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit Qwen2.5-VL malignancy scores using internal visual-token interventions."
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument(
        "--adapter",
        type=Path,
        default=Path("outputs/qwen_lora_merger_3epoch/adapter"),
    )
    parser.add_argument(
        "--all-manifest",
        type=Path,
        default=Path("manifests/qwen_token_gate_v1/breast_all.csv"),
    )
    parser.add_argument(
        "--eligible-manifest",
        type=Path,
        default=Path("manifests/qwen_token_gate_v1/breast_token_eligible.csv"),
    )
    parser.add_argument(
        "--manifest-summary",
        type=Path,
        default=Path("manifests/qwen_token_gate_v1/summary.json"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/qwen_token_gate")
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--protocol", default="docs/qwen_token_faithfulness_gate_protocol.md"
    )
    parser.add_argument("--gate-name", default="Qwen2.5-VL token-faithfulness Gate")
    args = parser.parse_args()

    all_rows = read_rows(args.all_manifest)
    eligible_rows = read_rows(args.eligible_manifest)
    eligible_keys = {row["key"] for row in eligible_rows}
    manifest_summary = json.loads(args.manifest_summary.read_text(encoding="utf-8"))
    if manifest_summary["status"] != "PASS":
        raise RuntimeError("Qwen token manifest prerequisites did not pass")
    device = torch.device(args.device)
    processor = AutoProcessor.from_pretrained(
        args.model,
        min_pixels=128 * 28 * 28,
        max_pixels=256 * 28 * 28,
        use_fast=False,
        local_files_only=True,
    )
    processor.tokenizer.padding_side = "right"
    token_ids = class_token_ids(processor)
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=args.device,
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    model.config.use_cache = False

    args.output_dir.mkdir(parents=True, exist_ok=True)
    partial_path = args.output_dir / "predictions.partial.json"
    results = []
    equivalence = None
    for index, row in enumerate(all_rows, start=1):
        is_eligible = row["key"] in eligible_keys
        scores, difference, metadata = score_row(
            model,
            processor,
            row,
            is_eligible,
            token_ids,
            device,
            check_equivalence=equivalence is None,
        )
        if difference is not None:
            equivalence = difference
            if equivalence > 1e-4:
                raise RuntimeError(
                    f"custom Qwen forward differs from library forward: {equivalence}"
                )
        results.append(
            {
                "key": row["key"],
                "patient_id": row["patient_id"],
                "label": int(row["label"]),
                "eligible": is_eligible,
                "probabilities": scores,
                "token_geometry": metadata,
            }
        )
        if index % 10 == 0 or index == len(all_rows):
            partial_path.write_text(
                json.dumps(results, indent=2) + "\n", encoding="utf-8"
            )
            print(f"[{index}/{len(all_rows)}]", flush=True)

    all_original = records_for_condition(results, "original")
    eligible_results = [row for row in results if row["eligible"]]
    eligible_records = {
        condition: records_for_condition(eligible_results, condition)
        for condition in CONDITIONS
    }
    original_metrics = binary_metrics(
        [row["label"] for row in all_original],
        [row["probability"] for row in all_original],
    )
    comparisons = {
        replacement: comparison_summary(
            eligible_records["original"],
            eligible_records[f"lesion_{replacement}"],
            eligible_records[f"control_{replacement}"],
        )
        for replacement in ("mean", "zero")
    }
    conditions = {
        "audit_and_size": manifest_summary["status"] == "PASS",
        "diagnostic_signal": bool(
            original_metrics["auroc"] >= 0.65
            and 0.10 <= original_metrics["predicted_malignant_rate"] <= 0.90
        ),
        "mean_specificity": bool(
            comparisons["mean"]["lesion_specificity_gap"] >= 0.02
            and comparisons["mean"]["lesion_specificity_gap_ci95"][0] > 0
        ),
        "differential_auroc_loss": comparisons["mean"][
            "differential_auroc_loss"
        ]
        >= 0.03,
        "zero_sensitivity": comparisons["zero"]["lesion_specificity_gap_ci95"][0]
        > 0,
        "forward_equivalence": equivalence is not None and equivalence <= 1e-4,
    }
    report = {
        "gate": args.gate_name,
        "protocol": args.protocol,
        "model": args.model,
        "adapter": str(args.adapter),
        "prompt": PROMPT,
        "class_token_ids": {"benign_0": token_ids[0], "malignant_1": token_ids[1]},
        "manifest_summary": manifest_summary,
        "custom_forward_max_absolute_class_logit_difference": equivalence,
        "all_original_metrics": original_metrics,
        "comparisons": comparisons,
        "conditions": conditions,
        "verdict": "GO" if all(conditions.values()) else "NO-GO",
        "predictions": results,
        "arguments": vars(args)
        | {
            "adapter": str(args.adapter),
            "all_manifest": str(args.all_manifest),
            "eligible_manifest": str(args.eligible_manifest),
            "manifest_summary": str(args.manifest_summary),
            "output_dir": str(args.output_dir),
        },
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    partial_path.unlink(missing_ok=True)
    print(
        json.dumps(
            {
                "verdict": report["verdict"],
                "conditions": conditions,
                "all_original_metrics": original_metrics,
                "comparisons": comparisons,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
