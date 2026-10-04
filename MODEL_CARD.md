# Model identity and limitations

This package audits **adapted** models; it is not a new foundation-model
pretraining release and is not a clinical diagnosis service.

| Model | Recorded adaptation |
|---|---|
| [`facebook/dinov2-base`](https://huggingface.co/facebook/dinov2-base) | Final two encoder blocks, layer norm and binary classifier; three seeds |
| [`Qwen/Qwen2.5-VL-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) | LoRA on q/v projections and visual merger; three seeds; 0/1 class-token scores |

Exact training arguments and any recorded Qwen model commit are available in
`configs/` and the corresponding `outputs/*/results.json`. A missing DINOv2
upstream revision was not retrospectively guessed; this is a reproducibility
limitation. Audit code uses `local_files_only=True`, so cache model files before
an image/model rerun. Model download is not required for saved-output analysis.

Own trained weights/adapters are **not distributed** at this stage. Retrain using
the recipes if you hold authorized data. Their expected locations are the
recorded `outputs/.../best_model.pt` and `outputs/.../adapter/` paths. Review
upstream model terms before using or redistributing weights.

The Qwen2.5-VL repository URL now redirects to Qwen3-VL. That change does not
justify replacing this paper's model or its Transformers 4.49.0 implementation.

## Interpretation limits

Hidden-token replacement avoids synthetic pixel editing but can still be
out-of-distribution. Group-level lesion reliance is not a classifier for
case-level correctness, calibrated confidence, biological causality or safe
clinical rejection. Static public images do not represent a full examination.
