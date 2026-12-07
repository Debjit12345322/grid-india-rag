# Answer evaluation: `section/bm25/date` (k3_rows) + `qwen2.5-8k` (dev split)

| metric | value (95% CI) | n |
|---|---|---|
| accuracy (answerable) | 79.6 (71-86) | 113 |
| abstained although answerable | 0.9 (0-5) | 113 |
| abstained when unanswerable | 90.9 (62-98) | 11 |
| hallucination rate (wrong among answered) | 20.4 (14-29) | |

Outcomes by type: `{"all_india_metric": {"correct": 12, "wrong": 1}, "argmax_state": {"wrong": 5, "correct": 6}, "intraday": {"correct": 7}, "missing_date": {"correct_abstain": 5}, "not_reported_geo": {"hallucinated": 1, "correct_abstain": 1}, "not_reported_metric": {"correct_abstain": 2}, "out_of_range": {"correct_abstain": 2}, "region_metric": {"correct": 20, "wrong": 9}, "state_metric": {"correct": 37, "abstained": 1, "wrong": 6}, "time_of_peak": {"wrong": 1, "correct": 8}}`

Wrong-answer kinds: `{"wrong_column": 5, "unexplained": 8, "wrong_row": 9}`

Median latency: 24394.0 ms. Per-question log: `answers_section_bm25_date_k3_rows_qwen2.5-8k_20261207-102237.jsonl`
