# What comparable repositories actually provide

Inspected 2026-10-04. This is a release-structure comparison, **not** a new
literature-novelty claim or an endorsement that every example fully reproduces
its paper. No third-party source code is vendored here.

| Official repository | Observed material | Adopted release practice |
|---|---|---|
| [DINOv2](https://github.com/facebookresearch/dinov2) | Model card, environment files, training/evaluation code, configurations and pretrained-weight links | Separate environment, recorded configuration, model identity and weight access |
| [MedSAM](https://github.com/bowang-lab/MedSAM) | Installation, preprocessing, single/multi-GPU training, inference, notebook tutorial, checkpoint link and license | Explicit preparation and runnable entry points; a small demonstration |
| [BUSSAM](https://github.com/bscs12/BUSSAM) | Model/data modules, requirements, train/test entry points, dataset layout and pretrained SAM instructions | Data layout, dependency list and train/evaluate separation |
| [BUSClean](https://github.com/hawaii-ai/bus-cleaning) | Modules, packaging script, demonstration notebooks, sample data and license | Demonstration and packaging documentation; we use synthetic inputs rather than patient sample images |
| [BUSTR](https://github.com/AAR-UNLV/BUSTR) | README, architecture image, dataset/model links and citation; README says code will be provided after publication | Useful for dataset/model link organization, **not** an example of already-complete runnable code |
| [Qwen VL](https://github.com/QwenLM/Qwen3-VL) | The former Qwen2.5-VL repository URL currently redirects to Qwen3-VL; current repository contains evaluation, fine-tuning, utilities and examples | Pin the experimental model/version instead of silently following the latest repository |

BUS-TokenAudit additionally provides saved per-case predictions, patient-cluster
statistical code, comparison against frozen numeric results, and an export-hash
catalog. Trained weights, patient images and report text are not included.
