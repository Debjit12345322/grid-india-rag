# Retrieval ablation (all split, embeddings: BAAI/bge-small-en-v1.5)

| configuration | n | doc@5 | evidence@1 | evidence@5 | MRR | Δ evidence@5 vs `section/bm25/date` |
|---|---|---|---|---|---|---|
| `section/bm25/date` | 30 | 93.3 (79-98) | 46.7 (30-64) | 80.0 (63-90) | 0.607 | - |
| `section/bm25/dategeo` | 30 | 93.3 (79-98) | 80.0 (63-90) | 90.0 (74-97) | 0.846 | +10.0 (+0 to +23) |

Percentages with 95% Wilson intervals; Δ is a paired bootstrap over the same questions (2,000 resamples).
