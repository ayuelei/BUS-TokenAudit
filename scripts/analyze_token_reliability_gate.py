from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.token_reliability import (
    build_reliability_scores,
    correctness_auroc,
    diagnostic_metrics,
    policy_metrics,
    risk_coverage_curve,
    stratified_bootstrap_reliability,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def keyed(rows: list[dict]) -> dict[str, dict]:
    result = {str(row["key"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate prediction key")
    return result


def probabilities(rows: list[dict]) -> dict[str, float]:
    return {str(row["key"]): float(row["probability"]) for row in rows}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the frozen token-evidence selective-diagnosis gate."
    )
    parser.add_argument(
        "--manifest-summary",
        type=Path,
        default=Path("manifests/token_reliability_v1/summary.json"),
    )
    parser.add_argument(
        "--dino-results", type=Path, default=Path("outputs/dino_token_gate/results.json")
    )
    parser.add_argument(
        "--qwen-results",
        type=Path,
        default=Path("outputs/qwen_token_replication/results.json"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/token_reliability_gate/results.json")
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    args = parser.parse_args()

    manifest_summary = json.loads(args.manifest_summary.read_text(encoding="utf-8"))
    for name, path in (("dino", args.dino_results), ("qwen", args.qwen_results)):
        if sha256_file(path) != manifest_summary["sources"][name]["sha256"]:
            raise ValueError(f"{name} result hash differs from frozen manifest")
    manifest_path = Path(manifest_summary["manifest"])
    if sha256_file(manifest_path) != manifest_summary["manifest_sha256"]:
        raise ValueError("common-case manifest hash mismatch")
    manifest = [json.loads(line) for line in manifest_path.read_text().splitlines()]
    keys = [row["key"] for row in manifest]
    labels = np.asarray([row["label"] for row in manifest], dtype=int)

    dino = json.loads(args.dino_results.read_text(encoding="utf-8"))
    qwen = json.loads(args.qwen_results.read_text(encoding="utf-8"))
    dino_original = probabilities(dino["ensemble_predictions"]["eligible_original"])
    dino_lesion = probabilities(
        dino["ensemble_predictions"]["interventions"]["lesion_mean"]
    )
    dino_control = probabilities(
        dino["ensemble_predictions"]["interventions"]["control_mean"]
    )
    qwen_eligible = qwen["ensemble"]["predictions"]["eligible"]
    qwen_original = probabilities(qwen_eligible["original"])
    qwen_lesion = probabilities(qwen_eligible["lesion_mean"])
    qwen_control = probabilities(qwen_eligible["control_mean"])

    dino_probability = np.asarray([dino_original[key] for key in keys])
    qwen_probability = np.asarray([qwen_original[key] for key in keys])
    dino_evidence = np.asarray(
        [
            abs(dino_lesion[key] - dino_original[key])
            - abs(dino_control[key] - dino_original[key])
            for key in keys
        ]
    )
    qwen_evidence = np.asarray(
        [
            abs(qwen_lesion[key] - qwen_original[key])
            - abs(qwen_control[key] - qwen_original[key])
            for key in keys
        ]
    )
    ensemble_probability = (dino_probability + qwen_probability) / 2
    scores = build_reliability_scores(
        dino_evidence, qwen_evidence, ensemble_probability
    )
    all_metrics = diagnostic_metrics(labels, ensemble_probability)
    policies = {
        name: policy_metrics(labels, ensemble_probability, scores[name], keys, 0.80)
        for name in ("evidence", "confidence", "combined")
    }
    evidence_correctness = correctness_auroc(
        labels, ensemble_probability, scores["evidence"]
    )
    dino_correctness = correctness_auroc(
        labels, dino_probability, scores["dino_evidence_rank"]
    )
    qwen_correctness = correctness_auroc(
        labels, qwen_probability, scores["qwen_evidence_rank"]
    )
    evidence_ba_change = (
        policies["evidence"]["retained"]["balanced_accuracy"]
        - all_metrics["balanced_accuracy"]
    )
    evidence_sensitivity_change = (
        policies["evidence"]["retained"]["sensitivity"]
        - all_metrics["sensitivity"]
    )
    combined_minus_confidence = (
        policies["combined"]["retained"]["balanced_accuracy"]
        - policies["confidence"]["retained"]["balanced_accuracy"]
    )
    bootstrap = stratified_bootstrap_reliability(
        labels,
        dino_probability,
        qwen_probability,
        dino_evidence,
        qwen_evidence,
        resamples=args.bootstrap_resamples,
    )
    bootstrap_estimates = bootstrap["estimates"]
    evidence_rejected = set(policies["evidence"]["rejected_keys"])
    confidence_rejected = set(policies["confidence"]["rejected_keys"])
    rejected_union = evidence_rejected | confidence_rejected
    overlap = {
        "evidence_rejected": len(evidence_rejected),
        "confidence_rejected": len(confidence_rejected),
        "intersection": len(evidence_rejected & confidence_rejected),
        "jaccard": float(
            len(evidence_rejected & confidence_rejected) / len(rejected_union)
        ),
    }
    label_counts = {str(label): int((labels == label).sum()) for label in (0, 1)}
    conditions = {
        "cohort_size": bool(
            len(labels) >= 200 and min(label_counts.values()) >= 50
        ),
        "evidence_correctness_discrimination": bool(
            evidence_correctness >= 0.60
            and bootstrap_estimates["evidence_correctness_auroc"]["ci95"][0] > 0.50
        ),
        "evidence_abstention_improvement": bool(
            evidence_ba_change >= 0.02
            and bootstrap_estimates["evidence_balanced_accuracy_change"]["ci95"][0]
            > 0
            and evidence_sensitivity_change >= -0.03
        ),
        "incremental_over_confidence": bool(
            combined_minus_confidence >= 0.01
            and bootstrap_estimates[
                "combined_minus_confidence_balanced_accuracy"
            ]["ci95"][0]
            > 0
        ),
        "model_family_directional_replication": bool(
            dino_correctness > 0.50 and qwen_correctness > 0.50
        ),
    }
    per_case = []
    for index, key in enumerate(keys):
        per_case.append(
            {
                "key": key,
                "label": int(labels[index]),
                "dino_probability": float(dino_probability[index]),
                "qwen_probability": float(qwen_probability[index]),
                "ensemble_probability": float(ensemble_probability[index]),
                "ensemble_correct": bool(
                    (ensemble_probability[index] >= 0.5) == labels[index]
                ),
                "dino_evidence": float(dino_evidence[index]),
                "qwen_evidence": float(qwen_evidence[index]),
                "evidence_rank": float(scores["evidence"][index]),
                "confidence_rank": float(scores["confidence"][index]),
                "combined_rank": float(scores["combined"][index]),
            }
        )
    report = {
        "gate": "Token-evidence selective diagnosis",
        "protocol": "docs/token_reliability_gate_protocol.md",
        "manifest_summary": manifest_summary,
        "cohort": {"n": len(labels), "label_counts": label_counts},
        "ensemble_all": all_metrics,
        "correctness_auroc": {
            "cross_model_evidence": evidence_correctness,
            "dino_evidence": dino_correctness,
            "qwen_evidence": qwen_correctness,
        },
        "policies_at_80_percent": policies,
        "observed_differences": {
            "evidence_balanced_accuracy_change": evidence_ba_change,
            "evidence_sensitivity_change": evidence_sensitivity_change,
            "combined_minus_confidence_balanced_accuracy": combined_minus_confidence,
            "evidence_rejected_minus_retained_error_rate": policies["evidence"][
                "rejected_error_rate"
            ]
            - policies["evidence"]["retained"]["error_rate"],
        },
        "bootstrap": bootstrap,
        "rejected_case_overlap": overlap,
        "risk_coverage": {
            name: risk_coverage_curve(
                labels, ensemble_probability, scores[name], keys
            )
            for name in ("evidence", "confidence", "combined")
        },
        "conditions": conditions,
        "verdict": "GO" if all(conditions.values()) else "NO-GO",
        "per_case": per_case,
        "arguments": {
            "manifest_summary": str(args.manifest_summary),
            "dino_results": str(args.dino_results),
            "qwen_results": str(args.qwen_results),
            "bootstrap_resamples": args.bootstrap_resamples,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("cohort", "correctness_auroc", "observed_differences", "conditions", "verdict")}, indent=2))


if __name__ == "__main__":
    main()
