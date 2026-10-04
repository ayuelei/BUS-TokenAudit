# BUS-UCLM Qwen geometry-manifest erratum

The first external-replication geometry manifest
(`manifests/token_external_replication_v1`) used
`processor.image_processor(PIL_image)` directly. During the first two Qwen
runs, both adapter seeds stopped at the same candidate before producing a
complete result. The real prompt path uses `qwen_vl_utils.process_vision_info`,
whose smart resize produced a 26x36 pre-merger grid for this cohort, whereas
the direct PIL call produced 26x38. One v1-eligible control shape could not be
placed on the actual grid.

No completed Qwen result existed, and no partial probability was inspected.
The builder was corrected to obtain geometry through `process_vision_info`,
matching the frozen evaluation path. The corrected immutable subset is v2;
v1 is retained solely as an audit trail and must not be used. The scientific
protocol, thresholds, model weights, and intervention rules are unchanged.
