# Portable export policy

This is a **derived code-only copy**, not the full research workspace and not a
newly created preregistration. Original protocols, manifests and evidence are
not changed by the export. The public copy:

- includes only BUS-TokenAudit, paper baselines/ablations, their dependencies,
  saved evidence and reproducibility disclosures;
- excludes Word drafts, internal formula guides, raw patient images, spotcheck
  images, model weights, clinical text, unrelated branches and locked cohorts;
- converts recorded local path prefixes to relative `data/`, repository-root
  and `antecedent/` paths;
- removes unused clinical descriptor columns from BUS-CoT training manifests;
- retains case ordering, public dataset identifiers, clustering codes, binary
  labels, geometry, probabilities and all numerical analysis results;
- updates **technical file-hash references in the exported JSON copies** after
  these transformations, preserving the source/export hash correspondence in
  `PUBLIC_EXPORT_MANIFEST.json`.

Source SHA-256 values identify original frozen files; export SHA-256 values
identify files in this repository. They are not interchangeable. JSON paths
and hash references differ, but prediction arrays, selection membership and
reported numerical results are unchanged. A verification utility checks every
export hash and internal hash-linked manifest.

Historical protocols/decisions, novelty scouting and superseded snapshots stay
in the local research archive, not the current public directory. The current
[reproduction specification](docs/AUDIT_SPECIFICATION.md) is a retrospective
summary of completed analyses, not a new preregistration. Implementation errata
and the official-test exposure disclosure remain public. The final third spatial geometry version
uses Qwen/BrEaST dilation2 n=110; n=109 belongs to the earlier geometric record.

Some training-result `design` strings were inherited from the earlier 512-image
pilot and are not authoritative for the full-data DINO recipe. Actual recorded
arguments, counts and `configs/` are authoritative; the original saved text is
not silently rewritten.

Cleanup preserves every previously exported `src/`, `scripts/`, `tests/`,
`configs/`, `manifests/` and `outputs/` file byte-for-byte, adding only verification
utilities/tests. Predictions, case identities/order, labels, geometry, training
arguments and numeric results therefore remain unchanged. A dedicated check
compares these files against the archived pre-cleanup export; offline statistical
reproduction independently regenerates the paper summaries. Old filename
prefixes needed by frozen checkpoints or analysis inputs are not cosmetic dead
branches and are not renamed. Git history is not rewritten by this cleanup.
