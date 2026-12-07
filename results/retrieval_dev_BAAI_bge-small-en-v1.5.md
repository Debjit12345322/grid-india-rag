# Retrieval ablation (dev split, embeddings: BAAI/bge-small-en-v1.5)

| configuration | n | doc@5 | evidence@1 | evidence@5 | MRR | Δ evidence@5 vs `section/bm25/date` |
|---|---|---|---|---|---|---|
| `section/bm25/date` | 113 | 100.0 (97-100) | 78.8 (70-85) | 98.2 (94-100) | 0.853 | - |
| `section/bm25/dategeo` | 113 | 100.0 (97-100) | 85.8 (78-91) | 100.0 (97-100) | 0.906 | +1.8 (+0 to +4) |

Percentages with 95% Wilson intervals; Δ is a paired bootstrap over the same questions (2,000 resamples).
