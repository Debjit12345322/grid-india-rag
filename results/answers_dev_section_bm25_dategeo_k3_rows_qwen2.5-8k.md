# Answer evaluation: `section/bm25/dategeo` (k3_rows) + `qwen2.5-8k` (dev split)

| metric | value (95% CI) | n |
|---|---|---|
| accuracy (answerable) | 93.8 (88-97) | 113 |
| abstained although answerable | 0.0 (0-3) | 113 |
| abstained when unanswerable | 90.9 (62-98) | 11 |
| hallucination rate (wrong among answered) | 7.0 (4-13) | |

Outcomes by type: `{"all_india_metric": {"correct": 12, "wrong": 1}, "argmax_state": {"correct": 8, "wrong": 3}, "intraday": {"correct": 7}, "missing_date": {"correct_abstain": 5}, "not_reported_geo": {"hallucinated": 1, "correct_abstain": 1}, "not_reported_metric": {"correct_abstain": 2}, "out_of_range": {"correct_abstain": 2}, "region_metric": {"correct": 27, "wrong": 2}, "state_metric": {"correct": 43, "wrong": 1}, "time_of_peak": {"correct": 9}}`

Wrong-answer kinds: `{"unexplained": 4, "wrong_column": 3}`

Median latency: 37975.35 ms. Per-question log: `answers_section_bm25_dategeo_k3_rows_qwen2.5-8k_20261207-143814.jsonl`
