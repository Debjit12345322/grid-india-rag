# grid-india-rag

Question answering over **3,345 daily Grid-India Power Supply Position reports (2017–2026)**, built on top of
[grid-india-pipeline](https://github.com/Debjit12345322/Grid-India-Pipeline). The focus is retrieval and
evaluation: every test question is generated from the pipeline's Postgres warehouse by SQL, so the
answers are checked against an independent source, not against the RAG system's own output.

> **Status.** The code runs end to end and its 31 tests pass (Python 3.11 and 3.13, Postgres 16 +
> pgvector), including an integration test on a synthetic 29-day corpus. **No number in this README is a
> result yet**: results come from your own full run (see [PLAN.md](PLAN.md)).

## Why this corpus is hard for RAG

- **Thousands of near-identical documents.** Every report has the same sections, the same row labels and
  similar numbers; only the date differs. An embedding of "Bihar energy met on 5 March 2021" is almost
  equally close to every Bihar row of every day. A generic pipeline retrieves the right *kind* of table from
  the wrong day.
- **The answer is a number in a table.** Reading the right row (state) and column (metric, MW vs MU) matters
  as much as finding the right page.
- **Two formats.** PDFs (2017–2022, display-rounded, labels wrapped around their numbers) and workbooks
  (2023 onwards, with a 15-minute time-series sheet).
- **Data date vs publication date.** The report for day D is published on D+1; a model that reads "Date of
  Reporting" answers for the wrong day.
- **Unanswerable questions look answerable.** 189 dates have no report. Ask about one and a naive system
  happily answers from the neighbouring day.

## How it works

```mermaid
flowchart LR
    W[(pipeline warehouse<br/>psp.raw_file, fact tables)] --> X[extract once<br/>text cache by SHA-256]
    X --> C[chunk<br/>fixed / section / section_noctx / row]
    C --> E[embed<br/>bge-small, 384-d]
    E --> V[(pgvector<br/>rag.embedding<br/>partial HNSW per strategy)]
    C --> B[BM25<br/>sparse matrix]
    Q[question] --> P[query parser<br/>dates, places, metrics]
    P --> R[retrieve<br/>dense + BM25, RRF,<br/>date filter, rerank]
    V --> R
    B --> R
    R --> L[LLM, JSON answer<br/>with citations]
    W --> G[eval set by SQL<br/>gold value + gold report]
    G --> M[metrics<br/>evidence@k, accuracy,<br/>hallucination, error kinds]
    R --> M
    L --> M
```

- **Section-aware chunking** reuses the pipeline's own section detection, so both repos read the reports the
  same way. The state table is split by region, labels are expanded (`UP (Uttar Pradesh)`), and every chunk
  gets a **contextual header** with the data date in five formats plus a description of the section.
- **Dates are normalised before BM25 tokenisation**: `05.03.2021`, `2021-03-05` and `March 5th, 2021` all
  become `5 march 2021`.
- **Metadata filtering**: the question's date is parsed and only that day's chunks are searched. If no report
  exists for the date, retrieval returns nothing and the system abstains without calling the model.
- **pgvector details**: embeddings for several models and strategies share one table; each (model, strategy)
  pair has a partial HNSW index on `embedding::vector(dim)`; date-filtered queries use an exact scan over the
  few dozen candidate chunks instead of post-filtering an approximate index.

## Setup (Mac)

```bash
# 0. Back up the warehouse, then give Postgres the pgvector extension (same Postgres 16, same data volume)
cd ../grid-india-pipeline
docker compose exec -T db pg_dump -U psp -Fc psp > psp_backup.dump
#    in docker-compose.yml change   image: postgres:16   to   image: pgvector/pgvector:pg16
docker compose up -d
#    if Postgres later warns about a collation version mismatch:
#    docker compose exec db psql -U psp -c "REINDEX DATABASE psp" -c "ALTER DATABASE psp REFRESH COLLATION VERSION"

# 1. Install (same virtualenv as the pipeline is fine)
cd ../grid-india-rag
pip install -e ../grid-india-pipeline
pip install -e ".[embed,llm,dev]"

# 2. Schema, then a quick slice before the full corpus
gridrag db-init
gridrag index --strategy section --since 2026-01-01 --workers 6
gridrag status
```

The full run (all 3,345 reports): `gridrag index --strategy fixed --strategy section --strategy section_noctx
--strategy row --workers 6`. Reading the ~2,000 PDFs is the slow part (minutes per hundred) and is done once;
re-chunking afterwards takes seconds. For answers, start Ollama (`ollama pull qwen2.5:7b`, or `qwen2.5:3b` on
an 8 GB Mac) or point `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` at any OpenAI-compatible API.

## Commands

| command | what it does |
|---|---|
| `gridrag db-init` | create the `vector` extension and the `rag` schema |
| `gridrag index --strategy S [...]` | extract, chunk, embed, build HNSW + BM25 (resumable; `--since/--until/--limit`) |
| `gridrag status` | what is extracted, chunked and embedded |
| `gridrag make-evalset [--scale 1.0]` | generate the question set with SQL ground truth → `data/evalset.jsonl` |
| `gridrag add-handwritten file.csv` | add your own questions (template: `data/handwritten_example.csv`) |
| `gridrag eval-retrieval --config section/hybrid/date` | one configuration, with breakdowns by type and file format |
| `gridrag ablate --split dev` | the whole grid → `results/retrieval_dev_<model>.md` |
| `gridrag show QID` | one question: gold answer, gold SQL, and where retrieval found (or missed) it |
| `gridrag ask "question"` | answer with citations (`--retrieve-only` to see the chunks) |
| `gridrag eval-answers --config ...` | generate and score answers → `results/answers_*.md`, per-question log in `runs/` |

A configuration is `strategy/retriever/filter[/rerank]`: strategy `fixed | section | section_noctx | row`,
retriever `dense | bm25 | hybrid`, filter `none | date | dategeo` (`dategeo`: date filter, then chunks
whose places match the question's places first).

## Evaluation design

| type | example | ground truth |
|---|---|---|
| state_metric | What was the maximum demand met in UP on 5 March 2021? | `psp.v_daily` |
| region_metric | How much solar generation was there in the Southern Region on 12/06/2024? | `psp.v_daily` |
| all_india_metric | What was the all-India demand diversity factor based on regional maximum demands on …? | `psp.v_daily` |
| time_of_peak | At what time did the Western Region hit its maximum demand on …? | minutes → HH:MM |
| argmax_state | Which state or UT in the Eastern Region had the highest energy met on …? | SQL `ORDER BY … LIMIT 1`, clear winners only |
| intraday | What was all-India solar generation at 13:00 on …? | `psp.fact_intraday` (workbook years) |
| missing_date / out_of_range | a normal question about a day with no report | must abstain |
| not_reported_geo / _metric | Andaman & Nicobar; IEX prices; temperature | must abstain |
| aggregate | average maximum demand in October 2023 | SQL; for the router (week 4) |
| parser_gap | the 26 PDF days where the pipeline could not read the max-demand row | none; reported separately |
| handwritten | your own phrasing, gold value by SQL | `psp.v_daily` |

- **Retrieval metrics**: `doc@k` (a chunk from the gold report in the top k) and `evidence@k` (a chunk from the
  gold report that contains the gold label and the gold value within the unit tolerance), MRR, with 95% Wilson
  intervals; configurations are compared with a paired bootstrap on the same questions.
- **Answer metrics**: accuracy, abstention on answerable and unanswerable questions, hallucination rate, and
  for every wrong number a cause found in the warehouse: `wrong_day`, `wrong_row` (another state),
  `wrong_column` (another metric), `unit`, or `unexplained`.
- **Splits** are by date (30% dev, 70% test), so no report is in both. Tune on dev; report test once.
- **Known bias**: the templates and the rule-based date parser were written together, so templated questions
  flatter the date filter. The hand-written questions and an LLM-based parser (week 3) measure that gap.

## Results

All numbers are on the **held-out test split** (dates never used for tuning), run once with the frozen
system: `section/bm25/dategeo`, 3 chunks read as rows (`--context 3 --read-rows`), `qwen2.5:7b` (8k context)
on an M1 Air. 95% Wilson intervals in brackets.

### Retrieval (302 answerable questions)

| configuration | evidence@5 | evidence@1 | MRR |
|---|---|---|---|
| naive: fixed windows / dense / no filter | 0.3% | | |
| section chunks without the date header / BM25 | 0.0% | | |
| section / BM25 / no filter | 88.7% | | |
| section / dense / date | 81.5% | | |
| section / hybrid (RRF) / date | 93.0% | | |
| row / BM25 / date | 80.5% | | |
| section / BM25 / date | 98.7% | | |
| **section / BM25 / dategeo** | **100%** | **85.4%** | **0.907** |

Takeaways: on near-identical daily reports the date is the document's identity, so the contextual date header
(0% → 88.7%) and the date filter matter far more than the embedding model. BM25 beats dense and hybrid here
because the questions hinge on exact names and numbers. One-chunk-per-row retrieval scores 0% on
"which state had the highest …" questions, since the answer needs the whole table.

### Answers (302 answerable + 29 unanswerable)

| | final system | naive baseline |
|---|---|---|
| accuracy (answerable) | **92.7%** [89–95] | 2.0% [1–4] |
| hallucination rate (wrong among answered) | **7.6%** [5–11] | 97.5% [95–99] |
| refused when unanswerable | **93.1%** (27/29) [78–98] | 48.3% [31–66] |
| refused although answerable | 0.3% | 25.2% |
| median latency (M1 Air, local 7B) | 33 s | 51 s |

The dev split gave 93.8% accuracy and 7.0% wrong answers, so the test result shows no sign of over-tuning.
By type: state metrics 122/126, time of peak 31/31, all-India 31/32, intraday 12/13, region metrics 62/71,
argmax 22/29. Of the 21 wrong answers, the warehouse explains 11 (9 wrong column, 1 wrong row, 1 wrong day);
10 are unexplained. Both unanswerable failures were invented values for a place the reports do not cover.

### What moved the number (dev, McNemar exact tests)

| change | accuracy | wrong |
|---|---|---|
| first end-to-end version | 77.9% | 22.1% |
| + read table rows, 3 chunks | 79.6% | 20.4% |
| + PDF tables rendered with named columns | 86.7% | 11.7% |
| + place-aware ordering (`dategeo`) | 93.8% | 7.0% |

First → final: 22 questions fixed, 4 broken (p = 0.0005). Named columns → dategeo: 8 fixed, 0 broken (p = 0.008).
Guards added along the way: no date in the question → ask which date; empty retrieval → abstain without
calling the LLM; output outside the JSON schema → counted as abstention.

### Hand-written questions (40, my own phrasing)

73.3% (22/30) answerable correct, 10/10 unanswerable refused. The 19-point gap to the templated set is the
honest measure of the parser bias noted above: 2 date formats the parser missed, 3 synonyms
("load shedding", "peak load", "consumption"), 1 place alias, 2 ambiguous questions.

### Ground-truth audit

20 gold values (10 PDF years, 10 workbook years) checked by hand against the original reports:
**20/20 matched** (PDFs checked by eye; workbooks by locating the raw cell with an independent reader, not the pipeline parser; 95% Wilson lower bound 84%).

### Limitations

- Templated questions share vocabulary with the parser; the hand-written score is the realistic one.
- Aggregates ("average in October 2023") are not answered by retrieval; they need a SQL route.
- 33 s per answer on a laptop CPU/GPU; a hosted model would cut this sharply.

## Layout

```
src/gridrag/
  pipeline.py        the only import of the pipeline package (loaders, section anchors, entity registry)
  extract.py         file -> cached text (parallel, by SHA-256)
  chunking/          fixed.py, workbook.py, pdf.py, render.py (headers, label expansion)
  embed.py           sentence-transformers or hashing (tests)
  index.py           rag.document / rag.chunk / rag.embedding, partial HNSW, resumable
  bm25.py            Okapi BM25 as a scipy sparse matrix, with date masks
  query.py           dates, places, metrics, aggregate intent
  retrieve.py        dense, BM25, RRF, date filter, cross-encoder rerank
  evalset.py         questions with SQL ground truth, dev/test split by date
  metrics.py         evidence check, recall@k, MRR, Wilson, paired bootstrap
  evaluate.py        retrieval runs and the ablation table
  answer.py          prompt, OpenAI-compatible client, JSON parsing
  score.py           answer scoring, error attribution, conformal abstention threshold
  cli.py             `gridrag ...`
tests/               unit tests on real NLDC fixtures; synth.py + test_integration.py (Postgres + pgvector)
```
