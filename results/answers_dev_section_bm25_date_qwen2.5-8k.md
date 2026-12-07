# Answer evaluation: `section/bm25/date` + `qwen2.5-8k` (dev split)

| metric | value (95% CI) | n |
|---|---|---|
| accuracy (answerable) | 77.9 (69-85) | 113 |
| abstained although answerable | 0.9 (0-5) | 113 |
| abstained when unanswerable | 90.9 (62-98) | 11 |
| hallucination rate (wrong among answered) | 22.1 (15-31) | |

Outcomes by type: `{"all_india_metric": {"correct": 11, "wrong": 2}, "argmax_state": {"correct": 9, "wrong": 2}, "intraday": {"correct": 7}, "missing_date": {"correct_abstain": 5}, "not_reported_geo": {"correct_abstain": 1, "hallucinated": 1}, "not_reported_metric": {"correct_abstain": 2}, "out_of_range": {"correct_abstain": 2}, "region_metric": {"correct": 17, "wrong": 12}, "state_metric": {"correct": 38, "abstained": 1, "wrong": 5}, "time_of_peak": {"wrong": 3, "correct": 6}}`

Wrong-answer kinds: `{"wrong_column": 9, "unexplained": 6, "wrong_row": 9}`

Median latency: 39086.1 ms. Per-question log: `answers_section_bm25_date_qwen2.5-8k_20261207-035233.jsonl`
