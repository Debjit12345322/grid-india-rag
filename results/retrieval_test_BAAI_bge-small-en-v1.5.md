# Retrieval ablation (test split, embeddings: BAAI/bge-small-en-v1.5)

| configuration | n | doc@5 | evidence@1 | evidence@5 | MRR | Δ evidence@5 vs `fixed/dense/nofilter` |
|---|---|---|---|---|---|---|
| `fixed/dense/nofilter` | 302 | 0.7 (0-2) | 0.0 (0-1) | 0.3 (0-2) | 0.001 | - |
| `section_noctx/bm25/nofilter` | 302 | 52.6 (47-58) | 0.0 (0-1) | 0.0 (0-1) | 0.000 | -0.3 (-1 to +0) |
| `section/bm25/nofilter` | 302 | 98.7 (97-99) | 70.2 (65-75) | 88.7 (85-92) | 0.780 | +88.4 (+84 to +92) |
| `section/bm25/date` | 302 | 100.0 (99-100) | 77.8 (73-82) | 98.7 (97-99) | 0.852 | +98.3 (+97 to +100) |
| `section/bm25/dategeo` | 302 | 100.0 (99-100) | 85.4 (81-89) | 100.0 (99-100) | 0.907 | +99.7 (+99 to +100) |
| `section/dense/date` | 302 | 100.0 (99-100) | 39.1 (34-45) | 81.5 (77-85) | 0.557 | +81.1 (+77 to +85) |
| `section/hybrid/date` | 302 | 100.0 (99-100) | 51.7 (46-57) | 93.0 (90-95) | 0.701 | +92.7 (+90 to +96) |
| `row/bm25/date` | 302 | 100.0 (99-100) | 69.2 (64-74) | 80.5 (76-85) | 0.753 | +80.1 (+76 to +85) |

Percentages with 95% Wilson intervals; Δ is a paired bootstrap over the same questions (2,000 resamples).
