from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from src.public_reproduction import compare_numeric_results, numeric_fields


PROTECTED_PREFIXES = ("src/", "scripts/", "tests/", "configs/", "manifests/", "outputs/")


def verified_inventory(root: Path) -> dict[str, str]:
    """Read only catalogued release files and verify their exact bytes."""
    catalog = json.loads((root / "PUBLIC_EXPORT_MANIFEST.json").read_text())
    entries: dict[str, str] = {}
    for row in catalog["entries"]:
        path = row["path"]
        if Path(path).is_absolute() or ".." in Path(path).parts or path in entries:
            raise ValueError(f"invalid/duplicate inventory path: {path}")
        actual = hashlib.sha256((root / path).read_bytes()).hexdigest()
        if actual != row["export_sha256"]:
            raise ValueError(f"inventory hash mismatch: {path}")
        entries[path] = actual
    return entries


def compare_public_cleanup(before: Path, after: Path) -> dict[str, Any]:
    """Reject any change/removal in existing inference, splits or saved evidence.

    Byte equality also verifies case IDs, ordering, labels and probability
    arrays, not merely rounded aggregate scores. New verification utilities are
    permitted; existing runtime code, tests and model configurations are frozen.
    """
    first, second = verified_inventory(before), verified_inventory(after)
    protected = sorted(path for path in first if path.startswith(PROTECTED_PREFIXES))
    for path in protected:
        if path not in second:
            raise ValueError(f"protected artifact removed: {path}")
        if first[path] != second[path]:
            raise ValueError(f"protected artifact changed: {path}")
    results = sorted(path for path in protected if path.startswith("outputs/") and path.endswith(".json"))
    checked = 0
    matching_nan = 0
    matching_inf = 0
    for path in results:
        left = numeric_fields(json.loads((before / path).read_text()))
        right = numeric_fields(json.loads((after / path).read_text()))
        # A historical oracle-ROI baseline has a zero control effect and hence
        # an infinite ratio. Preserve that signed undefined/nonfinite value;
        # do not loosen the finite-only paper-summary reproduction comparator.
        infinities = {key for key, value in left.items() if math.isinf(float(value))}
        if infinities != {key for key, value in right.items() if math.isinf(float(value))}:
            raise ValueError(f"infinite field mismatch: {path}")
        for key in infinities:
            if left[key] != right[key]:
                raise ValueError(f"signed infinity mismatch: {path}/{key}")
        comparison = compare_numeric_results(
            {key: value for key, value in left.items() if key not in infinities},
            {key: value for key, value in right.items() if key not in infinities},
        )
        checked += comparison["fields_checked"] + len(infinities)
        matching_nan += comparison["matching_undefined_nan_fields"]
        matching_inf += len(infinities)
    return {
        "protected_files_byte_identical": len(protected),
        "prediction_and_result_files_byte_identical": len(results),
        "manifest_files_byte_identical": sum(path.startswith("manifests/") for path in protected),
        "result_numeric_fields_checked": checked,
        "matching_undefined_nan_fields": matching_nan,
        "matching_signed_infinite_fields": matching_inf,
        "maximum_absolute_difference": 0.0,
        "removed_paths": sorted(first.keys() - second.keys()),
        "added_paths": sorted(second.keys() - first.keys()),
        "changed_unprotected_paths": sorted(path for path in first.keys() & second.keys() if first[path] != second[path]),
        "inference_performed": False,
        "raw_images_opened": False,
        "passed": True,
    }
