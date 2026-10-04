from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from scripts.evaluate_qwen_token_faithfulness_gate import (
    class_token_ids,
    prepare_row,
)
from src.lesion_grounding import file_sha256, read_rows
from src.qwen_token_faithfulness import (
    insert_visual_tokens,
    qwen_token_masks,
    replace_visual_tokens,
)
from src.token_spatial_controls import BOUNDARY_VARIANTS, condition_masks


ADAPTERS = {
    42: Path("outputs/qwen_lora_merger_3epoch/adapter"),
    43: Path("outputs/qwen_token_replication_seed43/adapter"),
    44: Path("outputs/qwen_token_replication_seed44/adapter"),
}


@torch.inference_mode()
def score_row(
    model: PeftModel,
    processor: AutoProcessor,
    row: dict[str, str],
    cohort: str,
    token_ids: tuple[int, int],
    device: torch.device,
    condition_batch_size: int,
    check_equivalence: bool,
) -> tuple[dict[str, float], float | None, dict[str, int]]:
    inputs = prepare_row(row, processor, device)
    base = model.get_base_model()
    grid = inputs["image_grid_thw"]
    grid_values = [int(value) for value in grid[0].tolist()]
    image_embeds = base.visual(
        inputs["pixel_values"].type(base.visual.dtype), grid_thw=grid
    )
    lesion, _ = qwen_token_masks(Path(row["mask_path"]), grid_values)
    eligibility = {
        variant: row[f"{variant}_eligible"] == "1"
        for variant in BOUNDARY_VARIANTS
    }
    masks = condition_masks(
        lesion,
        key=f"{cohort}|qwen|{row['key']}",
        eligibility=eligibility,
    )
    embeddings = {"original": image_embeds}
    for name, mask in masks.items():
        selected = torch.from_numpy(mask.reshape(-1)).to(device)
        embeddings[name] = replace_visual_tokens(image_embeds, selected, "mean")

    text_embeds = base.model.embed_tokens(inputs["input_ids"])
    names = list(embeddings)
    scores: dict[str, float] = {}
    for start in range(0, len(names), condition_batch_size):
        chunk_names = names[start : start + condition_batch_size]
        embedded_inputs = torch.cat(
            [
                insert_visual_tokens(
                    text_embeds,
                    inputs["input_ids"],
                    base.config.image_token_id,
                    embeddings[name],
                )
                for name in chunk_names
            ],
            dim=0,
        )
        repeats = len(chunk_names)
        repeated_ids = inputs["input_ids"].repeat(repeats, 1)
        repeated_attention = inputs["attention_mask"].repeat(repeats, 1)
        outputs = model(
            input_ids=repeated_ids,
            inputs_embeds=embedded_inputs,
            attention_mask=repeated_attention,
            image_grid_thw=grid.repeat(repeats, 1),
            use_cache=False,
        )
        final_indices = repeated_attention.sum(dim=1) - 1
        batch_indices = torch.arange(repeats, device=device)
        logits = outputs.logits[batch_indices, final_indices][:, list(token_ids)].float()
        probabilities = torch.softmax(logits, dim=1)[:, 1].cpu().tolist()
        scores.update(dict(zip(chunk_names, probabilities, strict=True)))

    equivalence = None
    if check_equivalence:
        direct = model(**inputs, use_cache=False)
        direct_index = inputs["attention_mask"].sum(dim=1) - 1
        direct_logits = direct.logits[0, direct_index[0], list(token_ids)].float()
        original_embedded_inputs = insert_visual_tokens(
            text_embeds,
            inputs["input_ids"],
            base.config.image_token_id,
            image_embeds,
        )
        reconstructed = model(
            input_ids=inputs["input_ids"],
            inputs_embeds=original_embedded_inputs,
            attention_mask=inputs["attention_mask"],
            image_grid_thw=grid,
            use_cache=False,
        )
        original_reconstructed_logits = reconstructed.logits[
            0, direct_index[0], list(token_ids)
        ].float()
        equivalence = float(
            (direct_logits - original_reconstructed_logits).abs().max().item()
        )
    metadata = {
        "grid_t": grid_values[0],
        "grid_h": grid_values[1],
        "grid_w": grid_values[2],
        "visual_tokens": len(image_embeds),
        "lesion_tokens": int(lesion.sum()),
        "conditions": len(scores),
    }
    return scores, equivalence, metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Qwen hidden-token spatial-control robustness interventions."
    )
    parser.add_argument("--cohort", choices=("breast", "bus_uclm"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument(
        "--manifest-summary",
        type=Path,
        default=Path("manifests/token_spatial_controls_v3/summary.json"),
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--condition-batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if args.condition_batch_size < 27:
        raise ValueError(
            "condition batch size must be at least 27 so every case uses one forward"
        )

    if args.adapter is None:
        args.adapter = ADAPTERS[args.seed]
    if args.manifest is None:
        args.manifest = Path(
            f"manifests/token_spatial_controls_v3/qwen_{args.cohort}.csv"
        )
    if args.output_dir is None:
        args.output_dir = Path(
            f"outputs/token_spatial_controls_v4/qwen_{args.cohort}_seed{args.seed}"
        )
    summary = json.loads(args.manifest_summary.read_text(encoding="utf-8"))
    source_key = f"qwen_{args.cohort}"
    if summary["status"] != "PASS":
        raise RuntimeError("spatial-control manifest did not pass")
    if file_sha256(args.manifest) != summary["manifest_sha256"][source_key]:
        raise RuntimeError("Qwen spatial-control manifest hash mismatch")

    rows = read_rows(args.manifest)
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
    predictions = []
    equivalence = None
    for index, row in enumerate(rows, start=1):
        scores, difference, metadata = score_row(
            model,
            processor,
            row,
            args.cohort,
            token_ids,
            device,
            args.condition_batch_size,
            check_equivalence=equivalence is None,
        )
        if difference is not None:
            equivalence = difference
            if equivalence > 1e-4:
                raise RuntimeError(f"custom Qwen forward mismatch: {equivalence}")
        predictions.append(
            {
                "key": row["key"],
                "patient_id": row["patient_id"],
                "label": int(row["label"]),
                "probabilities": scores,
                "token_geometry": metadata,
            }
        )
        if index % 10 == 0 or index == len(rows):
            partial_path.write_text(
                json.dumps(predictions, indent=2) + "\n", encoding="utf-8"
            )
            print(f"[{index}/{len(rows)}]", flush=True)

    report = {
        "gate": "token spatial-control robustness",
        "protocol": "docs/token_spatial_controls_protocol.md",
        "protocol_amendment": "docs/token_spatial_controls_protocol_amendment.md",
        "model_family": "qwen",
        "model": args.model,
        "adapter": str(args.adapter),
        "cohort": args.cohort,
        "seed": args.seed,
        "class_token_ids": {"benign_0": token_ids[0], "malignant_1": token_ids[1]},
        "manifest": str(args.manifest),
        "manifest_sha256": file_sha256(args.manifest),
        "manifest_source_summary": summary["sources"][source_key],
        "custom_forward_max_absolute_class_logit_difference": equivalence,
        "predictions": predictions,
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    partial_path.unlink(missing_ok=True)
    print(json.dumps({"cohort": args.cohort, "seed": args.seed, "images": len(rows)}))


if __name__ == "__main__":
    main()
