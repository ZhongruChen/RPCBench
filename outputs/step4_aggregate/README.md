# Step 4 aggregate

`sample_level_3judge_aggregate.jsonl` is the aggregation-stage audit artifact with 50,853 sample-model rows. `aggregation_validation_summary.json` records its checks. The empty `manual_review_required.jsonl` indicates that no unresolved rows remain in this released copy.

The downstream scripts in this repository consume the adjacent validated Step 5 aggregate. A keyed full-file comparison confirms that all D/L/S/F final values agree between the two 50,853-row files. The validation stage changes 137 rows' final strategy-label encoding while leaving the strategy score unchanged. They are therefore documented as adjacent stages rather than separate benchmark versions.
