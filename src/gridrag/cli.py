"""gridrag command line. Run `gridrag <command> -h` for options."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path

from gridrag.config import load_settings

log = logging.getLogger("gridrag")


def _conn(s):
    from gridrag.db import connect

    return connect(s.database_url)


def _date(v: str | None):
    return dt.date.fromisoformat(v) if v else None


def _evalset_path(s, a) -> Path:
    return Path(a.evalset) if getattr(a, "evalset", None) else s.data_dir / "evalset.jsonl"


# --------------------------------------------------------------------------- setup and indexing

def cmd_db_init(s, a):
    from gridrag.db import init_db

    with _conn(s) as conn:
        init_db(conn)
        v = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0]
    print(f"rag schema ready (pgvector {v})")


def cmd_status(s, a):
    from gridrag.extract import cache_path

    with _conn(s) as conn:
        cur, fmts = conn.execute("SELECT count(*), string_agg(DISTINCT file_format, ',') FROM psp.raw_file WHERE is_current").fetchone()
        rng = conn.execute("SELECT min(report_date), max(report_date) FROM psp.raw_file WHERE is_current").fetchone()
        print(f"pipeline: {cur} current reports ({fmts}), {rng[0]} to {rng[1]}")
        if not conn.execute("SELECT to_regclass('rag.chunk') IS NOT NULL").fetchone()[0]:
            print("rag schema missing: run `gridrag db-init`")
            return
        shas = [r[0] for r in conn.execute("SELECT sha256 FROM psp.raw_file WHERE is_current")]
        print(f"extraction cache: {sum(cache_path(s.cache_dir, x).exists() for x in shas)}/{len(shas)}")
        print(f"indexed documents: {conn.execute('SELECT count(*) FROM rag.document').fetchone()[0]}")
        for strat, n, docs, w in conn.execute(
                "SELECT strategy, count(*), count(DISTINCT doc_id), round(avg(n_words)) FROM rag.chunk GROUP BY 1 ORDER BY 1"):
            print(f"  chunks[{strat}]: {n} over {docs} reports, {w} words on average")
        for model, strat, n in conn.execute("SELECT model, strategy, count(*) FROM rag.embedding GROUP BY 1, 2 ORDER BY 1, 2"):
            print(f"  embeddings[{model} / {strat}]: {n}")


def cmd_extract(s, a):
    from gridrag.index import current_documents, extract_documents

    with _conn(s) as conn:
        docs = current_documents(conn, _date(a.since), _date(a.until), a.limit)
    st = extract_documents(s, docs, a.workers)
    print(f"reports: {len(docs)}; already cached: {st['cached_before']}; extracted now: {st['extracted']}; "
          f"failed: {len(st['failed'])}; file not found: {len(st['missing_files'])}")
    for sha, err in st["failed"][:10]:
        print(f"  failed {sha[:12]}: {err}")
    if st["missing_files"]:
        print(f"  e.g. missing {st['missing_files'][:3]} - set [pipeline] root in config.toml")


def cmd_index(s, a):
    from gridrag.embed import get_embedder
    from gridrag.index import current_documents, extract_documents, index_strategy

    embedder = get_embedder(s)
    with _conn(s) as conn:
        docs = current_documents(conn, _date(a.since), _date(a.until), a.limit)
        st = extract_documents(s, docs, a.workers)
        if st["extracted"] or st["failed"] or st["missing_files"]:
            print(f"extract: {st['extracted']} new, {len(st['failed'])} failed, {len(st['missing_files'])} files not found")
        for strategy in a.strategy:
            res = index_strategy(conn, s, embedder, strategy, docs, a.rebuild)
            print(f"[{strategy}] {json.dumps(res)}")


# --------------------------------------------------------------------------- evaluation

def cmd_make_evalset(s, a):
    from gridrag.evalset import DEFAULT_COUNTS, generate, save

    counts = {k: max(0, round(v * a.scale)) for k, v in DEFAULT_COUNTS.items()}
    with _conn(s) as conn:
        qs = generate(conn, counts, seed=a.seed or int(s.get("eval", "seed", 7)),
                      dev_percent=int(s.get("eval", "dev_percent", 30)))
    out = _evalset_path(s, a)
    save(qs, out)
    from collections import Counter

    by = Counter((q["type"], q["split"]) for q in qs)
    print(f"wrote {len(qs)} questions to {out}")
    for t in sorted({t for t, _ in by}):
        print(f"  {t:20s} dev {by[(t, 'dev')]:4d}   test {by[(t, 'test')]:4d}")


def cmd_add_handwritten(s, a):
    import csv

    from gridrag.evalset import from_handwritten, load, save

    with open(a.csv, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("question") or "").strip()]
    path = _evalset_path(s, a)
    existing = [q for q in load(path) if not q["qid"].startswith("hw")] if path.exists() else []
    with _conn(s) as conn:
        new = from_handwritten(conn, rows, int(s.get("eval", "seed", 7)), int(s.get("eval", "dev_percent", 30)))
    save(existing + new, path)
    print(f"{len(new)} hand-written questions added to {path} ({sum(q['answerable'] for q in new)} answerable)")


def _retrieval_setup(s, a):
    from gridrag.embed import get_embedder
    from gridrag.evalset import load

    questions = load(_evalset_path(s, a), a.split)
    if a.limit:
        questions = questions[: a.limit]
    return get_embedder(s), questions


def cmd_eval_retrieval(s, a):
    from gridrag.evaluate import DEFAULT_GRID, ablation_table, by_group, pct, run_retrieval, summarize
    from gridrag.retrieve import RetrievalConfig, get_reranker

    embedder, questions = _retrieval_setup(s, a)
    configs = a.config or (list(DEFAULT_GRID) if a.cmd == "ablate" else ["section/hybrid/date"])
    reranker = get_reranker(s) if any(c.endswith("/rerank") for c in configs) else None
    results = {}
    with _conn(s) as conn:
        for name in configs:
            cfg = RetrievalConfig.parse(name, k=int(s.get("retrieval", "k", 10)),
                                        candidates=int(s.get("retrieval", "candidates", 50)),
                                        rrf_k=int(s.get("retrieval", "rrf_k", 60)))
            rows = run_retrieval(conn, s, embedder, cfg, questions, reranker, s.runs_dir)
            results[cfg.name] = rows
            sm = summarize(rows)
            print(f"\n{cfg.name}  [{embedder.name}]  n={sm['n']}")
            if not sm["n"]:
                continue
            print("  " + "  ".join(f"evidence@{k} {pct(sm[f'evidence@{k}'])}" for k in (1, 5, 10)) + f"  MRR {sm['mrr']:.3f}")
            print(f"  doc@5 {pct(sm['doc@5'])}   date parsed {100 * sm['date_parse_rate']:.0f}%   p50 {sm['latency_ms_p50']:.0f} ms")
            for key in ("type", "file_format"):
                print(f"  evidence@5 by {key}: " + ", ".join(f"{g} {100 * p:.0f}% (n={n})" for g, (p, _lo, _hi, n) in by_group(rows, key).items()))
    if len(results) > 1:
        table = ablation_table(results)
        print("\n" + table)
        s.results_dir.mkdir(parents=True, exist_ok=True)
        out = s.results_dir / f"retrieval_{a.split}_{embedder.name.replace('/', '_')}.md"
        out.write_text(f"# Retrieval ablation ({a.split} split, embeddings: {embedder.name})\n\n{table}\n", encoding="utf-8")
        print(f"\nsaved {out}")


def cmd_ask(s, a):
    from gridrag.answer import answer, get_llm
    from gridrag.embed import get_embedder
    from gridrag.retrieve import RetrievalConfig, Retriever, get_reranker

    cfg = RetrievalConfig.parse(a.config)
    with _conn(s) as conn:
        r = Retriever(conn, s, get_embedder(s), cfg, get_reranker(s) if cfg.rerank else None)
        if a.retrieve_only:
            hits, info = r.search(a.question)
            print(f"parsed: dates={info.dates} geos={info.geos} metrics={info.metrics}")
            for h in hits:
                print(f"\n#{h.rank} {h.report_date} {h.section} (chunk {h.chunk_id}, score {h.score:.4f}, {h.sources})\n{h.body[:600]}")
            return
        pred = answer(a.question, r, get_llm(s), a.context or int(s.get("llm", "context_chunks", 5)), a.read_rows)
    print(pred["answer"])
    if pred.get("value") is not None:
        print(f"value: {pred['value']} {pred.get('unit') or ''}")
    for c in pred["context"]:
        mark = "*" if c["rank"] in (pred.get("citations") or []) else " "
        print(f" {mark}[{c['rank']}] {c['file_name']} | {c['date']} | {c['section']}")
    print(f"({pred['latency_ms']:.0f} ms{'' if pred.get('llm_called') else ', model not called'})")


def cmd_eval_answers(s, a):
    from gridrag.answer import answer, get_llm
    from gridrag.evalset import LOOKUP_TYPES, UNANSWERABLE_TYPES, load
    from gridrag.embed import get_embedder
    from gridrag.retrieve import RetrievalConfig, Retriever, get_reranker
    from gridrag.score import explain_wrong_number, score, summarize_answers

    types = LOOKUP_TYPES + UNANSWERABLE_TYPES + (("aggregate",) if a.include_aggregate else ())
    questions = load(_evalset_path(s, a), a.split, types)
    if a.limit:
        questions = questions[: a.limit]
    cfg = RetrievalConfig.parse(a.config)
    llm = get_llm(s)
    rows = []
    s.runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    n_ctx = a.context or int(s.get("llm", "context_chunks", 5))
    tag = f"k{n_ctx}" + ("_rows" if a.read_rows else "")
    run_path = s.runs_dir / f"answers_{cfg.name.replace('/', '_')}_{tag}_{llm.name.replace('/', '_').replace(':', '-')}_{stamp}.jsonl"
    with _conn(s) as conn, open(run_path, "w", encoding="utf-8") as f:
        r = Retriever(conn, s, get_embedder(s), cfg, get_reranker(s) if cfg.rerank else None)
        for i, q in enumerate(questions, 1):
            pred = answer(q["question"], r, llm, n_ctx, a.read_rows)
            res = score(q, pred)
            row = {"qid": q["qid"], "type": q["type"], "answerable": q["answerable"], "outcome": res["outcome"],
                   "latency_ms": pred["latency_ms"], "gold": q["answer"], "pred": {k: pred.get(k) for k in
                   ("answer", "value", "unit", "time", "entity", "citations", "abstain", "parse_error")},
                   "context": pred["context"]}
            if res["outcome"] == "wrong":
                row["error_kind"] = explain_wrong_number(conn, q, pred)
            rows.append(row)
            f.write(json.dumps(row, default=str) + "\n")
            if i % 25 == 0:
                print(f"  {i}/{len(questions)}", file=sys.stderr)
    sm = summarize_answers(rows)
    from gridrag.evaluate import pct

    text = (f"# Answer evaluation: `{cfg.name}` ({tag}) + `{llm.name}` ({a.split} split)\n\n"
            f"| metric | value (95% CI) | n |\n|---|---|---|\n"
            f"| accuracy (answerable) | {pct(sm['accuracy'])} | {sm['n_answerable']} |\n"
            f"| abstained although answerable | {pct(sm['abstain_when_answerable'])} | {sm['n_answerable']} |\n"
            f"| abstained when unanswerable | {pct(sm['abstain_when_unanswerable'])} | {sm['n_unanswerable']} |\n"
            f"| hallucination rate (wrong among answered) | {pct(sm['hallucination_rate'])} | |\n\n"
            f"Outcomes by type: `{json.dumps(sm['by_type'])}`\n\nWrong-answer kinds: `{json.dumps(sm['error_kinds'])}`\n\n"
            f"Median latency: {sm['latency_ms_p50']} ms. Per-question log: `{run_path.name}`\n")
    print(text)
    s.results_dir.mkdir(parents=True, exist_ok=True)
    (s.results_dir / f"answers_{a.split}_{cfg.name.replace('/', '_')}_{tag}_{llm.name.replace('/', '_').replace(':', '-')}.md").write_text(text, encoding="utf-8")


def cmd_show(s, a):
    from gridrag.embed import get_embedder
    from gridrag.evalset import load
    from gridrag.metrics import first_ranks, has_evidence
    from gridrag.retrieve import RetrievalConfig, Retriever

    q = next((x for x in load(_evalset_path(s, a)) if x["qid"] == a.qid), None)
    if q is None:
        sys.exit(f"{a.qid} not found")
    print(json.dumps({k: q[k] for k in ("qid", "type", "question", "report_date", "answer", "gold_doc_ids", "gold_sql") if k in q},
                     indent=2, default=str))
    with _conn(s) as conn:
        r = Retriever(conn, s, get_embedder(s), RetrievalConfig.parse(a.config))
        hits, info = r.search(q["question"])
    print(f"\nparsed dates {info.dates}; doc rank / evidence rank: {first_ranks(q, hits) if q.get('evidence') else 'n/a'}")
    for h in hits:
        gold = "GOLD" if h.doc_id in (q.get("gold_doc_ids") or []) else "    "
        ev = "EVIDENCE" if q.get("evidence") and h.doc_id in (q.get("gold_doc_ids") or []) and has_evidence(h.text, q["evidence"]) else ""
        print(f"#{h.rank:2d} {gold} {ev:8s} {h.report_date} {h.section:16s} {h.sources}")


# --------------------------------------------------------------------------- entry point

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gridrag", description=__doc__)
    p.add_argument("--settings", default=None, help="path to config.toml (default: ./config.toml)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("db-init", help="create the pgvector extension and the rag schema").set_defaults(fn=cmd_db_init)
    sub.add_parser("status", help="what is extracted, chunked and embedded").set_defaults(fn=cmd_status)

    def scope(sp):
        sp.add_argument("--since", help="YYYY-MM-DD")
        sp.add_argument("--until", help="YYYY-MM-DD")
        sp.add_argument("--limit", type=int)
        sp.add_argument("--workers", type=int, default=4, help="processes for reading PDFs")

    sp = sub.add_parser("extract", help="read report files into the text cache")
    scope(sp)
    sp.set_defaults(fn=cmd_extract)
    sp = sub.add_parser("index", help="chunk, embed and index reports for one or more strategies")
    scope(sp)
    sp.add_argument("--strategy", action="append", required=True, choices=["fixed", "section", "section_noctx", "row"])
    sp.add_argument("--rebuild", action="store_true", help="re-chunk documents that are already indexed")
    sp.set_defaults(fn=cmd_index)

    sp = sub.add_parser("make-evalset", help="generate questions with SQL ground truth")
    sp.add_argument("--evalset", help="output path (default data/evalset.jsonl)")
    sp.add_argument("--seed", type=int)
    sp.add_argument("--scale", type=float, default=1.0, help="multiply the default question counts")
    sp.set_defaults(fn=cmd_make_evalset)

    sp = sub.add_parser("add-handwritten", help="add your own questions (CSV) with SQL ground truth")
    sp.add_argument("csv")
    sp.add_argument("--evalset")
    sp.set_defaults(fn=cmd_add_handwritten)

    for name, helptext in (("eval-retrieval", "evaluate retrieval configurations"),
                           ("ablate", "run the default ablation grid")):
        sp = sub.add_parser(name, help=helptext)
        sp.add_argument("--config", action="append", help="strategy/retriever/filter[/rerank], e.g. section/hybrid/date")
        sp.add_argument("--split", default="dev", choices=["dev", "test", "all"])
        sp.add_argument("--evalset")
        sp.add_argument("--limit", type=int)
        sp.set_defaults(fn=cmd_eval_retrieval)

    sp = sub.add_parser("ask", help="answer one question with citations")
    sp.add_argument("question")
    sp.add_argument("--config", default="section/hybrid/date")
    sp.add_argument("--retrieve-only", action="store_true")
    sp.add_argument("--context", type=int, help="number of chunks given to the model (default: config)")
    sp.add_argument("--read-rows", action="store_true", help="show the model row-by-row text instead of tables")
    sp.set_defaults(fn=cmd_ask)

    sp = sub.add_parser("eval-answers", help="generate and score answers (needs an LLM endpoint)")
    sp.add_argument("--config", default="section/hybrid/date")
    sp.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    sp.add_argument("--evalset")
    sp.add_argument("--limit", type=int)
    sp.add_argument("--include-aggregate", action="store_true")
    sp.add_argument("--context", type=int, help="number of chunks given to the model (default: config)")
    sp.add_argument("--read-rows", action="store_true", help="show the model row-by-row text instead of tables")
    sp.set_defaults(fn=cmd_eval_answers)

    sp = sub.add_parser("show", help="inspect one eval question and what retrieval returns for it")
    sp.add_argument("qid")
    sp.add_argument("--config", default="section/hybrid/date")
    sp.add_argument("--evalset")
    sp.set_defaults(fn=cmd_show)
    return p


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    a = build_parser().parse_args(argv)
    a.fn(load_settings(a.settings), a)


if __name__ == "__main__":
    main()
