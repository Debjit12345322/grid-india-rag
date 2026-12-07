"""Answer generation with citations, from retrieved chunks, via any OpenAI-compatible endpoint.

The model must answer in JSON so the answer can be scored automatically. If retrieval returns nothing
(for example the date filter found no report for the asked day) the system abstains without calling
the model: "no report for that date" is the correct answer, and a model given unrelated days would
often guess.
"""
from __future__ import annotations

import json
import re
import time

SYSTEM_PROMPT = """You answer questions about India's power grid using only excerpts from Grid-India's daily \
Power Supply Position (PSP) reports.

Rules:
1. Use only the excerpts. Never use outside knowledge or estimate.
2. Each report describes the data date shown in its excerpt header; it is published the next day. Use the data \
date, and only an excerpt whose data date is exactly the date asked about.
3. Read the right row and column: check the state or region, the metric and the unit (MW is power, MU is energy).
4. If the excerpts do not contain the answer for exactly that date, place and metric, abstain.
5. For "which state / which region" questions, put the name in "entity" and its number in "value".

Reply with one JSON object and nothing else:
{"answer": "<one short sentence>", "value": <number or null>, "unit": "<MW|MU|%|ratio|...|null>", \
"time": "<HH:MM or null>", "entity": "<state or region name, or null>", "citations": [<excerpt numbers>], \
"abstain": <true|false>}"""


def build_messages(question: str, hits) -> list[dict]:
    parts = []
    for i, h in enumerate(hits, 1):
        d = h.report_date.isoformat() if h.report_date else "unknown"
        parts.append(f"[{i}] source: {h.file_name} | data date: {d} | section: {h.section}\n{h.text}")
    user = f"Question: {question}\n\nExcerpts:\n\n" + "\n\n".join(parts)
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


_JSON = re.compile(r"\{.*\}", re.DOTALL)


def parse_answer(text: str) -> dict:
    """Tolerant JSON extraction (models sometimes wrap JSON in prose or code fences)."""
    out = {"answer": text.strip()[:500], "value": None, "unit": None, "time": None, "entity": None,
           "citations": [], "abstain": False, "parse_error": None}
    m = _JSON.search(text or "")
    if not m:
        out["parse_error"] = "no JSON object"
        return out
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        out["parse_error"] = str(exc)
        return out
    if not isinstance(data, dict) or not {"answer", "value", "abstain"} & data.keys():
        out["parse_error"] = "reply did not follow the JSON format"
        out["abstain"] = True
        return out
    out.update({k: data.get(k, out[k]) for k in ("answer", "value", "unit", "time", "entity", "citations", "abstain")})
    if isinstance(out["value"], str):
        try:
            out["value"] = float(out["value"].replace(",", ""))
        except ValueError:
            out["value"] = None
    out["abstain"] = bool(out["abstain"])
    return out


class OpenAICompatibleLLM:
    def __init__(self, base_url: str, model: str, api_key: str = "not-needed", temperature: float = 0.0, timeout: float = 120):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model = model
        self.temperature = temperature
        self.name = model

    def complete(self, messages: list[dict]) -> str:
        kw = dict(model=self.model, messages=messages, temperature=self.temperature)
        try:
            resp = self.client.chat.completions.create(response_format={"type": "json_object"}, **kw)
        except Exception:  # noqa: BLE001 - some servers reject response_format; the prompt still asks for JSON
            resp = self.client.chat.completions.create(**kw)
        return resp.choices[0].message.content or ""


class StubLLM:
    """Deterministic stand-in for tests: returns a fixed reply (or one computed by `fn`)."""

    def __init__(self, reply: str | None = None, fn=None):
        self.reply = reply or '{"answer": "not found", "value": null, "abstain": true, "citations": []}'
        self.fn = fn
        self.name = "stub"

    def complete(self, messages: list[dict]) -> str:
        return self.fn(messages) if self.fn else self.reply


def get_llm(settings):
    return OpenAICompatibleLLM(settings.llm_base_url, settings.llm_model, settings.llm_api_key,
                               float(settings.get("llm", "temperature", 0.0)), float(settings.get("llm", "timeout_seconds", 120)))


def read_as_rows(conn, hits) -> None:
    """Retrieve with section chunks, read with row chunks: swap each hit's table for the same table written
    one row per line as 'Bihar [ER]: Energy Met (MU) = 142.89; ...', so the model cannot misread columns."""
    for h in hits:
        rows = conn.execute("SELECT body FROM rag.chunk WHERE strategy = 'row' AND doc_id = %s AND section = %s "
                            "ORDER BY ord", (h.doc_id, h.section.split(":")[0] if h.section.startswith("A:") else h.section)).fetchall()
        if not rows:
            continue
        lines, seen = [], set()
        for (body,) in rows:
            for ln in body.split("\n"):
                if ln and ln not in seen:
                    seen.add(ln)
                    lines.append(ln)
        h.body = "\n".join(lines)


def answer(question: str, retriever, llm, n_context: int = 5, read_rows: bool = False) -> dict:
    t0 = time.perf_counter()
    hits, info = retriever.search(question)
    hits = hits[:n_context]
    if read_rows and hits:
        read_as_rows(retriever.conn, hits)
    no_date = retriever.cfg.filter in ("date", "dategeo") and not info.dates and not info.needs_sql
    if not hits or no_date:
        msg = "Each report covers one day; which date do you mean?" if no_date else "No report in the corpus matches that date."
        pred = {"answer": msg, "value": None, "unit": None, "time": None,
                "entity": None, "citations": [], "abstain": True, "parse_error": None, "llm_called": False}
    else:
        raw = llm.complete(build_messages(question, hits))
        pred = parse_answer(raw)
        pred["raw"] = raw
        pred["llm_called"] = True
    pred["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    pred["context"] = [{"rank": h.rank, "chunk_id": h.chunk_id, "doc_id": h.doc_id, "file_name": h.file_name,
                        "date": h.report_date.isoformat() if h.report_date else None, "section": h.section} for h in hits]
    pred["parsed_dates"] = [d.isoformat() for d in info.dates]
    return pred
