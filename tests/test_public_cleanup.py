from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from src.public_cleanup import compare_public_cleanup


def export_fixture(root: Path, files: dict[str, str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        rows.append({"path": name, "export_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (root / "PUBLIC_EXPORT_MANIFEST.json").write_text(json.dumps({"entries": rows}))


def test_cleanup_permits_archived_docs_not_prediction_changes(tmp_path: Path) -> None:
    shared = {"outputs/a/results.json": '{"cases":[{"key":"a","p":0.2}],"undefined":NaN,"ratio":Infinity}',
              "manifests/a.csv": "key,label\na,0\n", "src/model.py": "# unchanged\n"}
    export_fixture(tmp_path / "before", {**shared, "docs/old_decision.md": "archive"})
    export_fixture(tmp_path / "after", {**shared, "docs/AUDIT_SPECIFICATION.md": "current"})
    report = compare_public_cleanup(tmp_path / "before", tmp_path / "after")
    assert report["protected_files_byte_identical"] == 3
    assert report["matching_undefined_nan_fields"] == 1
    assert report["matching_signed_infinite_fields"] == 1
    assert report["removed_paths"] == ["docs/old_decision.md"]


@pytest.mark.parametrize("path,new", [
    ("outputs/a/results.json", '{"p":0.21}'),
    ("outputs/a/results.json", '{"key":"another_case","p":0.2}'),
    ("manifests/a.csv", "key,label\na,1\n"),
    ("src/model.py", "# changed\n"),
])
def test_cleanup_rejects_prediction_identity_label_and_code_drift(tmp_path: Path, path: str, new: str) -> None:
    files = {"outputs/a/results.json": '{"key":"a","p":0.2}',
             "manifests/a.csv": "key,label\na,0\n", "src/model.py": "# unchanged\n"}
    export_fixture(tmp_path / "before", files)
    export_fixture(tmp_path / "after", {**files, path: new})
    with pytest.raises(ValueError, match="protected artifact changed"):
        compare_public_cleanup(tmp_path / "before", tmp_path / "after")


def test_cleanup_rejects_missing_evidence_and_bad_catalog(tmp_path: Path) -> None:
    files = {"outputs/a/results.json": '{"p":0.2}'}
    export_fixture(tmp_path / "before", files)
    export_fixture(tmp_path / "after", {})
    with pytest.raises(ValueError, match="protected artifact removed"):
        compare_public_cleanup(tmp_path / "before", tmp_path / "after")
    export_fixture(tmp_path / "after", files)
    (tmp_path / "after/outputs/a/results.json").write_text('{"p":0.3}')
    with pytest.raises(ValueError, match="inventory hash mismatch"):
        compare_public_cleanup(tmp_path / "before", tmp_path / "after")
