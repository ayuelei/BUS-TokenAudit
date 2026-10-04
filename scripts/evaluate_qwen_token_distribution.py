from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from scripts.evaluate_qwen_token_faithfulness_gate import (
    class_token_ids,
    prepare_row,
)
from scripts.evaluate_qwen_token_spatial_controls import ADAPTERS
from src.lesion_grounding import file_sha256, read_rows
from src.qwen_token_faithfulness import insert_visual_tokens, qwen_token_masks
from src.token_distribution_diagnostic import (
    embedding_shift_diagnostics,
    replace_tokens_from_donors,
)
from src.token_spatial_controls import build_spatial_masks, paired_donor_mask


@torch.inference_mode()
def score_row(
    model: PeftModel,
    processor: AutoProcessor,
    row: dict[str, str],
    cohort: str,
    token_ids: tuple[int, int],
    device: torch.device,
    check_equivalence: bool,
):
    inputs = prepare_row(row, processor, device)
    base = model.get_base_model()
    grid = inputs["image_grid_thw"]
    grid_values = [int(value) for value in grid[0].tolist()]
    image_embeds = base.visual(
        inputs["pixel_values"].type(base.visual.dtype), grid_thw=grid
    )
    lesion_array, _ = qwen_token_masks(Path(row["mask_path"]), grid_values)
    spatial = build_spatial_masks(
        lesion_array,
        key=f"{cohort}|qwen|{row['key']}|original",
        include_equal_count_controls=False,
    )
    lesion = torch.from_numpy(lesion_array.reshape(-1)).to(device)
    conditions = {"original": image_embeds}
    diagnostics = []
    for pair_index, background_array in enumerate(spatial.backgrounds):
        donor_array = paired_donor_mask(
            lesion_array,
            background_array,
            key=f"{cohort}|qwen|{row['key']}|{pair_index}",
        )
        background = torch.from_numpy(background_array.reshape(-1)).to(device)
        donor = torch.from_numpy(donor_array.reshape(-1)).to(device)
        conditions[f"pair{pair_index}_lesion"] = replace_tokens_from_donors(
            image_embeds, lesion, donor
        )
        conditions[f"pair{pair_index}_background"] = replace_tokens_from_donors(
            image_embeds, background, donor
        )
        diagnostics.append(embedding_shift_diagnostics(image_embeds, lesion, donor))

    text_embeds = base.model.embed_tokens(inputs["input_ids"])
    names = list(conditions)
    embedded_inputs = torch.cat(
        [
            insert_visual_tokens(
                text_embeds,
                inputs["input_ids"],
                base.config.image_token_id,
                conditions[name],
            )
            for name in names
        ],
        dim=0,
    )
    repeats = len(names)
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
    logits = outputs.logits[
        torch.arange(repeats, device=device), final_indices
    ][:, list(token_ids)].float()
    probabilities = torch.softmax(logits, dim=1)[:, 1].cpu().tolist()
    scores = dict(zip(names, probabilities, strict=True))

    equivalence = None
    if check_equivalence:
        direct = model(**inputs, use_cache=False)
        direct_index = inputs["attention_mask"].sum(dim=1) - 1
        direct_logits = direct.logits[0, direct_index[0], list(token_ids)].float()
        original_embeds = insert_visual_tokens(
            text_embeds,
            inputs["input_ids"],
            base.config.image_token_id,
            image_embeds,
        )
        reconstructed = model(
            input_ids=inputs["input_ids"],
            inputs_embeds=original_embeds,
            attention_mask=inputs["attention_mask"],
            image_grid_thw=grid,
            use_cache=False,
        )
        reconstructed_logits = reconstructed.logits[
            0, direct_index[0], list(token_ids)
        ].float()
        equivalence = float((direct_logits - reconstructed_logits).abs().max().item())
    diagnostic_summary = {
        name: float(np.mean([value[name] for value in diagnostics]))
        for name in diagnostics[0]
    }
    metadata = {
        "grid_t": grid_values[0],
        "grid_h": grid_values[1],
        "grid_w": grid_values[2],
        "visual_tokens": len(image_embeds),
        "lesion_tokens": int(lesion.sum().item()),
        "conditions": len(scores),
    }
    return scores, diagnostic_summary, equivalence, metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Qwen with same-image background-token donors."
    )
    parser.add_argument("--cohort", choices=("breast", "bus_uclm"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument(
        "--manifest-summary",
        type=Path,
        default=Path("manifests/token_distribution_diagnostic_v1/summary.json"),
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    key = f"qwen_{args.cohort}"
    if args.adapter is None:
        args.adapter = ADAPTERS[args.seed]
    if args.manifest is None:
        args.manifest = Path(f"manifests/token_distribution_diagnostic_v1/{key}.csv")
    if args.output_dir is None:
        args.output_dir = Path(
            f"outputs/token_distribution_diagnostic/qwen_{args.cohort}_seed{args.seed}"
        )
    summary = json.loads(args.manifest_summary.read_text(encoding="utf-8"))
    if summary["status"] != "PASS" or file_sha256(args.manifest) != summary["manifest_sha256"][key]:
        raise RuntimeError("donor-token manifest prerequisite failed")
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
    partial = args.output_dir / "predictions.partial.json"
    predictions = []
    equivalence = None
    for index, row in enumerate(rows, start=1):
        scores, diagnostics, difference, metadata = score_row(
            model,
            processor,
            row,
            args.cohort,
            token_ids,
            device,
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
                "embedding_diagnostics": diagnostics,
                "token_geometry": metadata,
            }
        )
        if index % 10 == 0 or index == len(rows):
            partial.write_text(json.dumps(predictions, indent=2) + "\n", encoding="utf-8")
            print(f"[{index}/{len(rows)}]", flush=True)
    report = {
        "gate": "same-image token-replacement distribution diagnostic",
        "protocol": "docs/token_intervention_distribution_protocol.md",
        "model_family": "qwen",
        "model": args.model,
        "adapter": str(args.adapter),
        "cohort": args.cohort,
        "seed": args.seed,
        "manifest": str(args.manifest),
        "manifest_sha256": file_sha256(args.manifest),
        "custom_forward_max_absolute_class_logit_difference": equivalence,
        "predictions": predictions,
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    partial.unlink(missing_ok=True)
    print(json.dumps({"cohort": args.cohort, "seed": args.seed, "images": len(rows)}))


if __name__ == "__main__":
    main()

