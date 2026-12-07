# Findings log

## 2026-12-06 - indexing
- All 3,325 reports extracted (0 failures). Section detection works in every year 2017-2026:
  100% of reports have section A, 5 state blocks per report (2020: 4.98, unreadable state tables).
- The 15-minute footnote/disclaimer chunk is identical every day and dominated dense search
  (top 10 = the same footnote from 10 different days). Removed it from indexing.
- For "energy met in Bihar on 26 May 2026": BM25 ranks the right table #1, dense ranks it #27.

## 2026-12-07 - first retrieval ablation (dev, n=113, bge-small)
| configuration | evidence@5 |
|---|---|
| fixed/dense/nofilter (naive baseline) | 0.0% |
| section_noctx/bm25/nofilter | 0.0% |
| section/bm25/nofilter | 93.8% |
| section/bm25/date | 99.1% (evidence@1 76.1%, MRR 0.857) |
| section/dense/date | 73.5% |
| section/hybrid/date | 91.2% (pdf 97%, xls 84%) |

- The contextual date header is the biggest lever: 0% -> 94% with the same chunks.
- The date filter adds the rest: 94% -> 99%.
- Dense hurts: adding it to BM25 (hybrid) lowers recall. Worse on xls (15-minute tables distract it).
- Caveats: n=113 (wide CIs); templated questions; date parser written with the templates.
  Check with hand-written questions. Test split not run yet.

## Open questions
- Does dense do better on row chunks (row/hybrid/date)?
- Does a reranker lift evidence@1 (76%)?

## 2026-12-07 - answer generation (dev, qwen2.5:7b with 8k context, section/bm25/date)
- Setup fixes: Ollama's default context window was cutting off prompts -> made qwen2.5-8k (num_ctx 8192).
  No-date guard: a question without a date gets "which date?" instead of searching every day.
  JSON check: a reply that ignores the answer format counts as a refusal, not an answer.
- First answer run (5 tables): accuracy 77.9%, wrong answers 22.1%, unanswerable refused 10/11.
  Retrieval was not the bottleneck (answer chunk in top 5: 99%); the model misread tables:
  9 wrong row, 9 wrong column, 6 unexplained. Region questions worst (17/29).

## Row chunks (answers the open question)
- Retrieval with one chunk per table row: evidence@5 74% (vs 99% for section chunks);
  "which state had the highest" questions 0% (one row cannot answer a comparison); dense 54% (vs 73.5%).
- Hypothesis rejected: row chunks do not rescue dense search. Kept rows only as a reading format.

## Reading format and context size (dev)
| setup | accuracy | wrong | wrong col | wrong row | median time |
|---|---|---|---|---|---|
| 5 tables | 77.9% | 22.1% | 9 | 9 | 39 s |
| 3 tables | 75.2% | 25.4% | 9 | 8 | 26 s |
| 3 tables as rows | 79.6% | 20.4% | 5 | 9 | 24 s |
- Differences not significant (McNemar p = 0.82 and 0.18, n = 113).

## Fix 1 - named columns in PDF tables
- Error analysis: all wrong-row and wrong-column errors came from PDF years (2017-2022), where columns are
  only positional. Typical error: the All-India TOTAL taken instead of the region (WR 1114 -> said 3940).
- Fix: write every PDF value with its column name, using the pipeline's own column-position rule
  ("Energy Met (MU): NR (Northern Region) = 1884; WR (Western Region) = 1785; ...").
- Result: accuracy 79.6% -> 86.7%, wrong answers 20.4% -> 11.7%, wrong row 9 -> 0. Retrieval unchanged (98.2%).
- Side effect: "which state" questions 6/11 -> 3/11; 3 answerable questions refused.
- Caveat: column names come from the same position rule that built the warehouse, so a rule error would
  be invisible to the evaluation. Needs the manual check against the original PDFs.

## Fix 2 - geo-aware ordering (dategeo)
- Cause of the remaining failures: with 3 chunks, sections listing every region (A, F, H) pushed out the
  one state table that mattered. The 3 refusals were correct behaviour on missing context.
- Fix: after the date filter, chunks covering the place named in the question go first.
- Retrieval (dev): answer ranked #1 78.8% -> 85.8%, in top 5 98.2% -> 100%, MRR 0.853 -> 0.906.
- Answers (dev): accuracy 86.7% -> 93.8%, wrong answers 11.7% -> 7.0%, answerable-but-refused 3 -> 0,
  "which state" questions 3/11 -> 8/11.

## Dev progression and significance
| step | accuracy | wrong answers |
|---|---|---|
| first version | 77.9% | 22.1% |
| + row format, 3 chunks | 79.6% | 20.4% |
| + named PDF columns | 86.7% | 11.7% |
| + geo ordering | 93.8% | 7.0% |
- First version -> final: lost 4, gained 22, exact McNemar p = 0.0005.
- PDF fix -> geo ordering: lost 0, gained 8, p = 0.008.
- Dev is optimistic by construction (three fixes chosen from dev errors); the test split is the honest number.

## Hand-written questions (30 answerable + 10 unanswerable, written separately from the templates)
- Retrieval: top 5 80% -> 90% with geo ordering; ranked #1 47% -> 80%.
- Answers: accuracy 73.3% (22/30) vs 93.8% on templated dev; unanswerable refused 10/10
  (including Mumbai, Andaman, installed solar capacity, power price, missing dates).
- The 8 failures: 2 unparsed date formats (deliberate: "Independence Day 2019", "2024/07/10");
  3 synonyms the model did not map ("load shedding" x2, "peak load" + misspelt "chattisgarh");
  1 place not recognised ("across the country"); 2 ambiguous questions (MW vs MU; evening peak vs max demand).
- Takeaway: retrieval holds up on real wording; the gap is vocabulary. Templated scores overstate real use.
- Data note: region time-of-peak is not in the 2019 PDF reports; hand-written time questions use 2021+.

## Next
- Frozen system for the test split: section/bm25/dategeo, 3 chunks, row format.
- v2 (after the test run): glossary-based query rewriting (load shedding -> energy shortage, peak load ->
  max demand, consumption -> energy met, across the country -> All India) + more date formats;
  validate on 20 new questions written independently.
- Still to do: manual check of 20 gold values against the original PDFs/XLS.

## Ground-truth audit (Dec 8)
20 random gold values (10 PDF, 10 XLS) vs original files: 20/20 match.
PDFs opened in Acrobat; XLS checked with scripts/audit_xls.py (raw cells, not the pipeline parser).
First XLS pass was invalid (files never opened, then a NaN bug in the check); redone.
Test split, frozen system: 92.7% accuracy, 7.6% wrong-when-answered, 27/29 refusals; naive 2.0%.
