# Answer evaluation: `section/bm25/dategeo` (k3_rows) + `qwen2.5-8k` (test split)

| metric | value (95% CI) | n |
|---|---|---|
| accuracy (answerable) | 92.7 (89-95) | 302 |
| abstained although answerable | 0.3 (0-2) | 302 |
| abstained when unanswerable | 93.1 (78-98) | 29 |
| hallucination rate (wrong among answered) | 7.6 (5-11) | |

Outcomes by type: `{"all_india_metric": {"correct": 31, "wrong": 1}, "argmax_state": {"correct": 22, "wrong": 7}, "intraday": {"correct": 12, "wrong": 1}, "missing_date": {"correct_abstain": 10}, "not_reported_geo": {"correct_abstain": 4, "hallucinated": 2}, "not_reported_metric": {"correct_abstain": 5}, "out_of_range": {"correct_abstain": 8}, "region_metric": {"correct": 62, "wrong": 8, "abstained": 1}, "state_metric": {"correct": 122, "wrong": 4}, "time_of_peak": {"correct": 31}}`

Wrong-answer kinds: `{"wrong_row": 1, "unexplained": 10, "wrong_day": 1, "wrong_column": 9}`

Median latency: 33491.7 ms. Per-question log: `answers_section_bm25_dategeo_k3_rows_qwen2.5-8k_20261207-163339.jsonl`
