# Token spatial-control manifest erratum

`manifests/token_spatial_controls_v2` inherited Qwen grid dimensions from the
earlier token manifests. Those dimensions were computed by calling the image
processor alone. During the first spatial-control Qwen run, an exact-shape
control assertion showed that the full prompted processor call can round some
images to a neighboring multiple of 28 pixels, producing a different visual
grid.

The affected v2 Qwen runs were stopped and are not analyzed. Version v3
recomputes every Qwen grid with the exact frozen prompt, chat template,
`process_vision_info`, pixel bounds, and full processor call used during model
inference. DINO geometry is unchanged. This correction was made before any
spatial-control effect was summarized or inspected.

An incomplete directory created by a Python boolean typo during v2 manifest
construction is retained as `manifests/token_spatial_controls_v2_incomplete`;
it has no summary, was never used for inference, and is not an analysis input.

