# Answer evaluation: `section/bm25/dategeo` (k3_rows) + `qwen2.5-8k` (all split)

| metric | value (95% CI) | n |
|---|---|---|
| accuracy (answerable) | 73.3 (56-86) | 30 |
| abstained although answerable | 10.0 (3-26) | 30 |
| abstained when unanswerable | 100.0 (72-100) | 10 |
| hallucination rate (wrong among answered) | 18.5 (8-37) | |

Outcomes by type: `{"handwritten": {"abstained": 3, "correct": 22, "wrong": 5}, "handwritten_unanswerable": {"correct_abstain": 10}}`

Wrong-answer kinds: `{"unexplained": 2, "wrong_row": 1, "wrong_column": 2}`

Median latency: 34849.149999999994 ms. Per-question log: `answers_section_bm25_dategeo_k3_rows_qwen2.5-8k_20261207-160243.jsonl`
