from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "PUBLIC_EXPORT_MANIFEST.json").read_text())
    for entry in manifest["entries"]:
        path = root / entry["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["export_sha256"]:
            raise ValueError(f"export hash mismatch: {entry['path']}")
        text = path.read_text(encoding="utf-8")
        private_prefix = "/private/" + "Pycharm_Project/"
        placeholder = "$" + "{DATA_ROOT}"
        if private_prefix in text or placeholder in text:
            raise ValueError(f"unresolved private path: {entry['path']}")
        if re.search(r"(?:gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{30,}|hf_[A-Za-z0-9]{25,})", text):
            raise ValueError(f"possible credential: {entry['path']}")
        if path.suffix == ".py":
            for node in ast.walk(ast.parse(text)):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in {"src", "scripts"}:
                    candidate = root / (node.module.replace(".", "/") + ".py")
                    if not candidate.is_file():
                        raise FileNotFoundError(f"missing local import: {node.module}")
    linked = 0
    for folder in ("token_spatial_controls_v3", "token_distribution_diagnostic_v1"):
        directory = root / "manifests" / folder
        summary = json.loads((directory / "summary.json").read_text())
        for key, expected in summary["manifest_sha256"].items():
            path = directory / f"{key}.csv"
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"manifest reference mismatch: {folder}/{key}")
            linked += 1
    print(json.dumps({"files_verified": len(manifest["entries"]),
                      "linked_manifests_verified": linked, "passed": True}, indent=2))


if __name__ == "__main__":
    main()
