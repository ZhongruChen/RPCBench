# Step 3 release scope

`judge_inputs/full/by_error_type/` contains 110 durable shards: 10 error types × 11 tested models, totaling 50,853 records. Each record includes the tested model's response and, when available, model reasoning content.

The historical raw natural-language completions from the three judge models and the full per-judge parsed rows are not present in this snapshot. `judge_parsed/parse_summary.json` is metadata only. Therefore the released aggregate can be inspected and used for metrics, but it cannot be rebuilt from historical raw judge completions without rerunning the judge APIs.
