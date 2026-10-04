# Targeted novelty audit: lesion-matched hidden-token interventions

**Search date:** 2026-09-29  
**Scope:** medical VLM/VFM visual grounding, faithfulness perturbations,
region/token ablation, and ultrasound grounding. This is a targeted scoping
audit for paper positioning, not a systematic review or proof of priority.

## Search approach

Primary-paper and official venue pages were searched across arXiv, OpenReview,
MICCAI Open Access, CVF Open Access, and Nature Portfolio using combinations of:

- `medical VLM visual token intervention faithfulness lesion grounding`;
- `medical token ablation visual grounding`;
- `hidden token intervention medical imaging foundation model`;
- `matched background lesion ablation medical image model`; and
- `breast ultrasound VLM grounding faithfulness lesion evidence`.

Works were retained when they directly manipulated visual evidence or visual
tokens, evaluated spatial grounding/faithfulness, or represented the closest
ultrasound-specific grounding work. Generic explainability maps and ordinary
classification papers were excluded.

## Closest direct competitors

| Work | Setting and intervention | Relation to BUS-TokenAudit |
|---|---|---|
| [Do Clinical VLMs Need Dense Visual Tokens?](https://openreview.net/pdf/8812411ad2688a104a7224416ffa989f65f10d10.pdf) (2026, preliminary) | LLaVARad chest-X-ray report generation; selects, removes, or randomly samples visual tokens before LLM projection | Closest hidden-token medical audit. It asks whether dense tokens are necessary, but does not use lesion masks, equal-shape background controls, breast ultrasound, cross-architecture replication, or multi-cohort patient-cluster inference. Must be cited prominently. |
| [Mechanisms of Object Localization in VLMs](https://arxiv.org/abs/2605.19792) (CVPR 2026) | General-domain LLaVA/InternVL mechanistic study with object-mask token ablation, random tokens, attention knockout, and causal mediation | Establishes that object-aligned token ablation is not new in general VLM mechanistic interpretability. BUS-TokenAudit's defensible novelty is medical lesion auditing and its matched spatial control/validation design, not token ablation itself. |
| [MedVIGIL](https://arxiv.org/abs/2605.07919) (2026) | Clinician-authored medical VQA benchmark; false premises, laterality changes, and ROI-corrupted images test refusal under broken evidence | Strong evidence that accuracy, grounding, and safe refusal are distinct. Operates primarily through input/evidence corruption and behavior, rather than matched internal lesion/background token replacement. Its negative boundary aligns with this repository's failed abstention gate. |
| [Do Medical VLMs Actually See?](https://arxiv.org/abs/2607.03647) (2026) | Blank, shuffled, absent, and CLIP hard-negative image substitutions on four medical VQA datasets; grounding metrics plus contrastive training | Audits global visual reliance and text shortcuts. It does not localize a known lesion or match lesion geometry with a within-image background intervention. |
| [Evaluating Reasoning Faithfulness in Medical VLMs](https://arxiv.org/abs/2510.11196) (ML4H 2025) | Controlled text/image cues for chest-X-ray VQA; reader-validated evaluation of clinical fidelity, attribution, and confidence tone | Directly supports the finding that answer accuracy and explanation faithfulness decouple, but targets generated reasoning rather than hidden spatial token dependence. |
| [CAST](https://arxiv.org/abs/2608.17427) (MICCAI 2026) | Automatically discovers anatomy, uses occlusion-induced answer-likelihood drops, then contrastive decoding to reduce hallucination | Region-level counterfactual intervention is methodologically adjacent, but it is an inference-time mitigation method without expert lesion masks or matched background token geometry. |
| [CounterVHD](https://papers.miccai.org/miccai-2026/0266-Paper4284.html) (MICCAI 2026) | External grounding verifier compares response entities with mutually exclusive semantic counterfactuals for CT/MRI hallucination detection | Uses semantic/box counterfactuals and an external verifier rather than intervening inside the audited model's visual representation. |
| [Sonomate](https://www.nature.com/articles/s41551-025-01578-3) (Nature Biomedical Engineering 2026) | Fetal-ultrasound video–text grounding; ablates vocabulary terms according to grounding scores | Closest ultrasound grounding context, but it studies anatomy-aware multimodal alignment and word removal, not lesion-defined hidden visual-token reliance. |

## Novelty conclusion

The broad claim “first token-ablation audit of a medical VLM” is **not
defensible**. Token intervention and medical evidence-perturbation work now
exist, including a close chest-X-ray hidden-token study.

The narrower contribution remains differentiated in the searched literature:

> A lesion-annotation-defined, equal-shape/equal-count matched-background
> hidden-token intervention protocol for breast ultrasound, replicated across
> a visual foundation model and a large vision-language model, three trained
> seeds per family, two external cohorts, and patient-cluster uncertainty.

Use “to our knowledge” only with that full compound statement, and preferably
describe the work as extending medical VLM grounding audits to a fine-grained,
lesion-matched and cross-architecture design rather than claiming invention of
token ablation.

## Positioning implications

1. Cite the dense-token chest-X-ray study and CVPR mechanistic-ablation work in
   the opening related-work paragraph; hiding them would invite an immediate
   novelty objection.
2. Make the equal-shaped distant-background control the methodological center.
   A simple lesion-versus-no-lesion ablation is no longer enough.
3. Treat DINOv2 and Qwen jointly. Qwen alone would look like another medical
   VLM visual-reliance audit; cross-architecture agreement is a stronger and
   less crowded contribution.
4. Lead with the pixel-artifact validation failure. It motivates internal
   intervention and distinguishes the work from ROI corruption/occlusion.
5. Include the negative abstention result. It empirically sharpens the field's
   distinction between grounding, correctness, and safe refusal.

## Remaining novelty risk

The 2026 literature is moving quickly, and at least one closest comparator is
still anonymous/preliminary. A final search should be rerun immediately before
submission, including citation chaining from the dense-token study, MedVIGIL,
and the CVPR object-localization paper. The current evidence supports a strong
specialized methods contribution, but not an unqualified “industry blank” or
“first medical token intervention” claim.
