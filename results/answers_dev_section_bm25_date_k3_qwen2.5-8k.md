# Answer evaluation: `section/bm25/date` (k3) + `qwen2.5-8k` (dev split)

| metric | value (95% CI) | n |
|---|---|---|
| accuracy (answerable) | 75.2 (67-82) | 113 |
| abstained although answerable | 0.9 (0-5) | 113 |
| abstained when unanswerable | 81.8 (52-95) | 11 |
| hallucination rate (wrong among answered) | 25.4 (18-34) | |

Outcomes by type: `{"all_india_metric": {"correct": 12, "wrong": 1}, "argmax_state": {"wrong": 6, "correct": 5}, "intraday": {"correct": 7}, "missing_date": {"correct_abstain": 5}, "not_reported_geo": {"hallucinated": 2}, "not_reported_metric": {"correct_abstain": 2}, "out_of_range": {"correct_abstain": 2}, "region_metric": {"correct": 18, "wrong": 11}, "state_metric": {"correct": 36, "abstained": 1, "wrong": 7}, "time_of_peak": {"wrong": 2, "correct": 7}}`

Wrong-answer kinds: `{"wrong_column": 9, "unexplained": 10, "wrong_row": 8}`

Median latency: 25542.45 ms. Per-question log: `answers_section_bm25_date_k3_qwen2.5-8k_20261207-093157.jsonl`
