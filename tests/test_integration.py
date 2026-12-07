"""End to end on a synthetic 30-day corpus: pipeline load -> index -> eval set -> retrieval and answers.

Needs TEST_DATABASE_URL (a throwaway database with pgvector) and the pipeline package. Uses the hash
embedder, so no model is downloaded.
"""
import datetime as dt
import json

from conftest import MAY_26
from synth import build_corpus

LAST = dt.date(2026, 5, 26)
MISSING = dt.date(2026, 5, 10)


def _settings(tmp_path, url):
    from gridrag.config import Settings

    return Settings({"database": {"url": url}, "pipeline": {"root": str(tmp_path)},
                     "paths": {"cache_dir": "cache", "index_dir": "indexes", "data_dir": "data", "runs_dir": "runs",
                               "results_dir": "results"},
                     "embedding": {"backend": "hash", "hash_dim": 256}}, tmp_path)


def test_end_to_end(tmp_path, pg_url, monkeypatch):
    from gridindia.config import Settings as PipelineSettings
    from gridindia.db import init_db as pipeline_init
    from gridindia.load import load_raw_zone

    from gridrag.answer import StubLLM, answer
    from gridrag.db import connect, init_db
    from gridrag.embed import get_embedder
    from gridrag.evalset import LOOKUP_TYPES, generate, load, save
    from gridrag.evaluate import ablation_table, run_retrieval, summarize
    from gridrag.index import current_documents, extract_documents, index_strategy
    from gridrag.retrieve import RetrievalConfig, Retriever
    from gridrag.score import score

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("EMBED_BACKEND", "hash")
    days = build_corpus(MAY_26, tmp_path / "raw", LAST, 30, skip={MISSING})
    assert len(days) == 29

    ps = PipelineSettings({"paths": {"raw_dir": "raw"}, "database": {"url": pg_url}}, tmp_path)
    s = _settings(tmp_path, pg_url)
    with connect(pg_url) as conn:
        pipeline_init(conn)
        assert load_raw_zone(ps, conn)["ok"] == 29
        init_db(conn)
        docs = current_documents(conn)
        assert len(docs) == 29 and docs[-1].report_date == LAST
        st = extract_documents(s, docs, workers=1)
        assert st["extracted"] == 29 and not st["failed"] and not st["missing_files"]
        emb = get_embedder(s)
        for strategy in ("fixed", "section", "section_noctx", "row"):
            res = index_strategy(conn, s, emb, strategy, docs)
            assert res["docs"] == 29 and res["embedded"] == res["chunks"] > 29
        again = index_strategy(conn, s, emb, "section", docs)              # resumable: nothing new to do
        assert again["docs"] == 0 and again["embedded"] == 0
        n_hnsw = conn.execute("SELECT count(*) FROM pg_indexes WHERE schemaname = 'rag' AND indexname LIKE 'emb_hnsw_%'").fetchone()[0]
        assert n_hnsw == 4

        counts = {"state_metric": 40, "region_metric": 20, "all_india_metric": 10, "time_of_peak": 10, "argmax_state": 10,
                  "intraday": 10, "missing_date": 1, "out_of_range": 2, "not_reported_geo": 2, "not_reported_metric": 2,
                  "aggregate": 0, "parser_gap": 0}
        qs = generate(conn, counts, seed=3)
        save(qs, s.data_dir / "evalset.jsonl")
        qs = load(s.data_dir / "evalset.jsonl")
        lookups = [q for q in qs if q["type"] in LOOKUP_TYPES]
        assert len(lookups) >= 80 and {q["split"] for q in qs} == {"dev", "test"}
        assert all(q["gold_doc_ids"] and q["evidence"]["labels"] for q in lookups)
        assert [q for q in qs if q["type"] == "missing_date"][0]["report_date"] == MISSING.isoformat()

        # The hash "embedder" is only a stand-in, so the assertions are on BM25, which is meaningful here.
        results = {}
        for name in ("fixed/bm25/none", "section_noctx/bm25/none", "section/bm25/none", "section/bm25/date", "section/bm25/dategeo",
                     "section/hybrid/date", "row/bm25/date"):
            cfg = RetrievalConfig.parse(name, k=10)
            results[cfg.name] = run_retrieval(conn, s, emb, cfg, qs, out_dir=s.runs_dir)
        ev5 = {name: summarize(rows)["evidence@5"][0] for name, rows in results.items()}
        best = summarize(results["section/bm25/date"])
        assert best["doc@1"][0] == 1.0 and best["date_parse_rate"] == 1.0
        assert ev5["section/bm25/date"] >= 0.9, ev5
        assert summarize(results["section/bm25/dategeo"])["evidence@1"][0] >= summarize(results["section/bm25/date"])["evidence@1"][0], ev5
        # Without a date in the chunk text, near-identical daily reports cannot be told apart...
        assert ev5["section_noctx/bm25/nofilter"] < 0.3 and ev5["fixed/bm25/nofilter"] < 0.3, ev5
        # ...and the contextual header alone recovers most of it.
        assert ev5["section/bm25/nofilter"] > ev5["section_noctx/bm25/nofilter"] + 0.5, ev5
        table = ablation_table(results, baseline="fixed/bm25/nofilter")
        assert "section/bm25/date" in table and "Δ" in table
        print("\n" + table)

        # No report for the date: retrieval is empty and the system abstains without calling the model.
        retriever = Retriever(conn, s, emb, RetrievalConfig.parse("section/hybrid/date"))
        md = next(q for q in qs if q["type"] == "missing_date")

        def boom(_messages):
            raise AssertionError("LLM must not be called when nothing was retrieved")

        pred = answer(md["question"], retriever, StubLLM(fn=boom))
        assert pred["abstain"] and not pred["llm_called"] and score(md, pred)["outcome"] == "correct_abstain"

        # The model sees excerpts labelled with their data date, and the scorer accepts a correct reading.
        q = next(q for q in lookups if q["type"] == "state_metric")

        def reader(messages):
            user = messages[1]["content"]
            assert f"data date: {q['report_date']}" in user
            return json.dumps({"answer": "x", "value": q["answer"]["value"], "abstain": False, "citations": [1]})

        assert score(q, answer(q["question"], retriever, StubLLM(fn=reader)))["outcome"] == "correct"
