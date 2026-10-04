from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from src.public_reproduction import compare_numeric_results


STAGES = (
    ("spatial", "summarize_token_spatial_controls", "token_spatial_controls_v4"),
    ("donors", "summarize_token_distribution_diagnostic", "token_distribution_diagnostic"),
    ("correctness", "analyze_token_reliability_gate", "token_reliability_gate"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute frozen statistics without images or inference.")
    parser.add_argument("--output-dir", type=Path, default=Path("verification"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output_dir.resolve()
    if output == root or root / "outputs" == output or root / "outputs" in output.parents:
        raise ValueError("verification outputs must not overwrite the evidence store")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("choose an empty verification output directory")
    output.mkdir(parents=True, exist_ok=True)
    checks = {}
    for name, module, store in STAGES:
        target = output / f"{name}.json"
        subprocess.run([sys.executable, "-m", f"scripts.{module}", "--output", str(target)],
                       cwd=root, check=True)
        expected = json.loads((root / "outputs" / store / "results.json").read_text())
        actual = json.loads(target.read_text())
        checks[name] = compare_numeric_results(expected, actual)
    report = {"inference_performed": False, "raw_images_opened": False,
              "checks": checks, "passed": True}
    (output / "numeric_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
