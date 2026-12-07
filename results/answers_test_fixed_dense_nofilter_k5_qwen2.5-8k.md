# Answer evaluation: `fixed/dense/nofilter` (k5) + `qwen2.5-8k` (test split)

| metric | value (95% CI) | n |
|---|---|---|
| accuracy (answerable) | 2.0 (1-4) | 302 |
| abstained although answerable | 25.2 (21-30) | 302 |
| abstained when unanswerable | 48.3 (31-66) | 29 |
| hallucination rate (wrong among answered) | 97.5 (95-99) | |

Outcomes by type: `{"all_india_metric": {"wrong": 25, "abstained": 6, "correct": 1}, "argmax_state": {"wrong": 23, "correct": 5, "abstained": 1}, "intraday": {"wrong": 9, "abstained": 4}, "missing_date": {"hallucinated": 6, "correct_abstain": 4}, "not_reported_geo": {"hallucinated": 3, "correct_abstain": 3}, "not_reported_metric": {"correct_abstain": 5}, "out_of_range": {"correct_abstain": 2, "hallucinated": 6}, "region_metric": {"wrong": 53, "abstained": 18}, "state_metric": {"abstained": 37, "wrong": 89}, "time_of_peak": {"abstained": 10, "wrong": 21}}`

Wrong-answer kinds: `{"unexplained": 213, "wrong_column": 2, "unit": 2, "wrong_day": 2, "wrong_row": 1}`

Median latency: 51346.7 ms. Per-question log: `answers_fixed_dense_nofilter_k5_qwen2.5-8k_20261207-192729.jsonl`
