# Released outputs

- `step1_recllm_inputs`: all 4,623 rendered inputs and audit mappings;
- `step2_runner`: model-matrix provenance only; response text is embedded in Step 3 judge-input records;
- `step3_judge`: 50,853 tested-model response/judge-input records plus metadata;
- `step4_aggregate`: aggregation-stage audit copy;
- `step5_judge_validation`: canonical aggregate consumed by Steps 6 and 7;
- `step6_metrics`: main benchmark tables and figures;
- `step7_analysis`: outputs for analyses actually mapped to the paper.

Each large stage writes durable files as it completes; the release does not depend on an uncommitted database or temporary table.
