import datetime as dt

import numpy as np

from gridrag.answer import parse_answer
from gridrag.bm25 import BM25Index
from gridrag.embed import HashEmbedder
from gridrag.metrics import paired_bootstrap, wilson
from gridrag.retrieve import RetrievalConfig, rrf
from gridrag.score import conformal_threshold, score

D1, D2 = dt.date(2026, 5, 25), dt.date(2026, 5, 26)
ROWS = [
    (1, D1, "Data date: Monday 25 May 2026. Section C Eastern Region. States | Max demand | Energy Met (MU)\nBihar | 8001 | 140.12"),
    (2, D2, "Data date: Tuesday 26 May 2026. Section C Eastern Region. States | Max demand | Energy Met (MU)\nBihar | 8031 | 142.89"),
    (3, D2, "Data date: Tuesday 26 May 2026. Section A All India and regional. Energy Met (MU) | 1884 | 1785.3"),
]


def test_bm25_ranks_and_filters(tmp_path):
    idx = BM25Index.build(ROWS)
    assert idx.search("Bihar energy met on 26/05/2026", 3)[0][0] == 2
    assert [c for c, _ in idx.search("Bihar", 3, dates=[D1])] == [1]
    assert idx.search("zzzz", 3) == []
    idx.save(tmp_path / "bm")
    again = BM25Index.load(tmp_path / "bm")
    assert again.search("Bihar 25 May 2026", 1)[0][0] == 1


def test_rrf_and_config_names():
    fused = rrf({"dense": [(1, 0.9), (2, 0.8)], "bm25": [(2, 5.0), (3, 4.0)]}, k=60)
    assert fused[0][0] == 2 and fused[0][2] == {"dense": 2, "bm25": 1}
    cfg = RetrievalConfig.parse("row/bm25/date/rerank")
    assert (cfg.strategy, cfg.retriever, cfg.filter, cfg.rerank) == ("row", "bm25", "date", True)
    assert RetrievalConfig.parse("fixed/dense/none").name == "fixed/dense/nofilter"
    assert RetrievalConfig.parse("section/bm25/dategeo").filter == "dategeo"


def test_hash_embedder_is_normalised_and_deterministic():
    e = HashEmbedder(64)
    v = e.embed_docs(["Bihar energy met", "Bihar energy met"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1) and np.allclose(v[0], v[1])


def test_stats_helpers():
    p, lo, hi = wilson(45, 50)
    assert lo < p < hi <= 1
    d, lo, hi = paired_bootstrap(np.zeros(100), np.ones(100))
    assert d == 1 and lo == 1


def test_parse_and_score_answers():
    pred = parse_answer('Sure!\n```json\n{"answer": "142.89 MU", "value": "142.89", "unit": "MU", "abstain": false}\n```')
    q = {"answer": {"kind": "number", "value": 142.89, "abs_tol": 0.051, "rel_tol": 5e-4}}
    assert pred["value"] == 142.89 and score(q, pred)["outcome"] == "correct"
    assert score(q, {"value": 140.12, "abstain": False})["outcome"] == "wrong"
    assert score(q, {"value": None, "abstain": True})["outcome"] == "abstained"
    assert score({"answer": {"kind": "abstain"}}, {"abstain": False, "value": 5})["outcome"] == "hallucinated"
    assert score({"answer": {"kind": "time", "hhmm": "09:05"}}, {"time": "9:05", "abstain": False})["outcome"] == "correct"
    ent = {"answer": {"kind": "entity", "labels": ["Uttar Pradesh", "UP"]}}
    assert score(ent, {"entity": "Uttar Pradesh", "answer": "UP had the most", "abstain": False})["outcome"] == "correct"


def test_conformal_threshold_controls_confident_errors():
    rng = np.random.default_rng(0)
    s = rng.uniform(size=2000)
    wrong = rng.uniform(size=2000) > s          # low confidence -> more often wrong
    lam = conformal_threshold(s, wrong, alpha=0.05)
    assert 0 < lam < 1 and np.mean((s >= lam) & wrong) <= 0.05
