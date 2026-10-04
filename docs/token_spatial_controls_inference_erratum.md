# Token spatial-control inference erratum

The first complete v3 Qwen spatial-control run used condition chunks of 12 to
limit memory. During result validation, its original-score AUROC differed from
the prior Qwen audit more than expected. A direct check showed that bfloat16
Qwen class logits can change slightly with the number of conditions evaluated
in the same batch. Original, lesion, and four primary backgrounds happened to
share a chunk, but some boundary and spatial-gradient conditions did not.

To prevent batch composition from entering any contrast, the final v4
inference requires all original and intervention conditions for a case (at
most 27) to be evaluated in one model call. The two L20 GPUs have sufficient
memory for this. v3 probabilities are retained but excluded from the final
summary. Token geometry, masks, models, seeds, cohorts, statistical analysis,
and decision thresholds are unchanged. This correction was made before the
decision document and README ledger were written.

