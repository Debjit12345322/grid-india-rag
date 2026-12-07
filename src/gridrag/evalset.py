"""Generate the evaluation set from the warehouse.

Every answerable question is a SQL lookup on psp.fact_daily / psp.fact_intraday, so the ground truth
comes from the pipeline's parser, not from the RAG system being tested, and the gold document is the
raw file the value was loaded from (lineage via file_id).

Question types
  lookup (one report):  state_metric, region_metric, all_india_metric, time_of_peak, argmax_state, intraday
  unanswerable:         missing_date (inside the covered range but no report was available),
                        out_of_range, not_reported_geo (A&N, Lakshadweep), not_reported_metric (prices, weather)
  aggregate (needs SQL, for the router later): monthly averages / totals / peak day
  parser_gap (diagnostic): days where the pipeline could not read the max-demand row; there is no
                        ground truth, they are reported separately and never scored

Dates are split into dev and test by a hash of the date, so no report appears in both splits.
"""
from __future__ import annotations

import calendar
import datetime as dt
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from gridrag.pipeline import REGION_NAMES, R, entity_name, geo_labels
from gridrag.text import fmt_num, minutes_to_hhmm

EXCLUDE_DATES = {dt.date(2020, 3, 24)}            # every region reports zero demand (pipeline README)
QUESTION_ENTITY_TYPES = ("state", "ut", "utility")  # railways and single industrial consumers are left out
TOLERANCE = {  # unit -> (absolute, relative). Tight enough that the previous day's value is wrong.
    "MW": (1.0, 5e-4), "MU": (0.051, 5e-4), "pct": (0.051, 0.0), "ratio": (0.0015, 0.0),
    "index": (0.0015, 0.0), "Hz": (0.006, 0.0),
}
DEFAULT_COUNTS = {
    "state_metric": 170, "region_metric": 100, "all_india_metric": 45, "time_of_peak": 40, "argmax_state": 40,
    "intraday": 20, "missing_date": 15, "out_of_range": 10, "not_reported_geo": 8, "not_reported_metric": 7,
    "aggregate": 30, "parser_gap": 26,
}
LOOKUP_TYPES = ("state_metric", "region_metric", "all_india_metric", "time_of_peak", "argmax_state", "intraday", "handwritten")
UNANSWERABLE_TYPES = ("missing_date", "out_of_range", "not_reported_geo", "not_reported_metric", "handwritten_unanswerable")

STATE_TEMPLATES = {
    "max_demand_met_mw": ["What was the maximum demand met in {geo} on {date}?",
                          "How much peak demand (MW) did {geo} meet on {date}?",
                          "On {date}, what was {geo}'s maximum demand met during the day?"],
    "energy_met_mu": ["How much energy was met in {geo} on {date}?",
                      "What was the energy met (MU) for {geo} on {date}?",
                      "On {date}, how many million units of electricity did {geo} get from the grid?"],
    "energy_shortage_mu": ["What was the energy shortage in {geo} on {date}?",
                           "How much energy shortage (MU) did {geo} report on {date}?"],
    "shortage_at_max_demand_mw": ["What was {geo}'s shortage during maximum demand on {date}?",
                                  "How many MW short was {geo} at its maximum demand on {date}?"],
    "drawal_schedule_mu": ["What was the drawal schedule of {geo} on {date}?",
                           "How much energy was {geo} scheduled to draw from the grid on {date}?"],
    "od_ud_mu": ["What was {geo}'s over-drawal/under-drawal (OD/UD) in MU on {date}?",
                 "By how much did {geo} over- or under-draw from the grid on {date}?"],
}
STATE_WEIGHTS = {"max_demand_met_mw": 3, "energy_met_mu": 3, "energy_shortage_mu": 1, "shortage_at_max_demand_mw": 1,
                 "drawal_schedule_mu": 1, "od_ud_mu": 1}
REGION_TEMPLATES = {
    "max_demand_met_mw": ["What was the maximum demand met in {geo} on {date}?", "What peak demand did {geo} meet on {date}?"],
    "energy_met_mu": ["How much energy was met in {geo} on {date}?", "What was the energy met in {geo} on {date}, in MU?"],
    "demand_met_evening_peak_mw": ["What was the demand met during the evening peak in {geo} on {date}?",
                                   "How much demand did {geo} meet at the evening peak on {date}?"],
    "peak_shortage_mw": ["What was the peak shortage in {geo} on {date}?"],
    "energy_shortage_mu": ["What was the energy shortage in {geo} on {date}?"],
    "solar_gen_mu": ["How much solar generation was there in {geo} on {date}?", "What was the solar generation (MU) in {geo} on {date}?"],
    "wind_gen_mu": ["How much wind generation was there in {geo} on {date}?"],
    "hydro_gen_mu": ["What was the hydro generation in {geo} on {date}?"],
}
REGION_WEIGHTS = {"max_demand_met_mw": 3, "energy_met_mu": 3, "demand_met_evening_peak_mw": 1, "peak_shortage_mw": 1,
                  "energy_shortage_mu": 1, "solar_gen_mu": 2, "wind_gen_mu": 1, "hydro_gen_mu": 1}
ALL_INDIA_TEMPLATES = {
    "freq_fvi": "What was the frequency variation index (FVI) of the all-India grid on {date}?",
    "freq_pct_in_band": "For what percentage of time was the grid frequency within the 49.9-50.05 Hz band on {date}?",
    "diversity_factor_regional": "What was the all-India demand diversity factor based on regional maximum demands on {date}?",
    "peak_demand_solar_hr_mw": "What was the all-India maximum demand met during solar hours on {date}?",
    "peak_demand_nonsolar_hr_mw": "What was the all-India maximum demand met during non-solar hours on {date}?",
    "gen_coal_mu": "How much electricity did coal plants generate across all of India on {date} (gross, MU)?",
    "gen_total_mu": "What was the total gross generation in all of India on {date}?",
}
TIME_TEMPLATES = ["At what time did {geo} hit its maximum demand on {date}?",
                  "What time was the maximum demand met in {geo} on {date}?"]
ARGMAX_TEMPLATES = {"energy_met_mu": "Which state or UT in the {region} had the highest energy met on {date}?",
                    "max_demand_met_mw": "Which state or UT in the {region} met the highest maximum demand on {date}?"}
INTRADAY_TEMPLATES = {"ts_solar_mw": "What was all-India solar generation at {time} on {date}?",
                      "ts_demand_met_mw": "What was the all-India demand met at {time} on {date}?",
                      "ts_wind_mw": "What was all-India wind generation at {time} on {date}?"}
NOT_REPORTED_GEOS = ["Andaman and Nicobar Islands", "Lakshadweep"]
NOT_REPORTED_METRIC_TEMPLATES = [
    "What was the day-ahead market clearing price on IEX on {date}?",
    "What was the maximum temperature recorded in {state} on {date}?",
    "How many electricity consumers did {state} have on {date}?",
    "How many days of coal stock did {state}'s thermal plants hold on {date}?",
]


# --------------------------------------------------------------------------- phrasing

def phrase_date(d: dt.date, rng: random.Random) -> str:
    suffix = "th" if 11 <= d.day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(d.day % 10, "th")
    forms = [f"{d.day} {d:%B} {d.year}", f"{d:%B} {d.day}, {d.year}", f"{d.day}{suffix} {d:%B} {d.year}",
             f"{d:%d/%m/%Y}", d.isoformat(), f"{d:%d.%m.%Y}", f"{d.day} {d:%b} {d.year}"]
    return rng.choices(forms, weights=[4, 3, 2, 2, 1, 1, 1])[0]


def phrase_geo(code: str, rng: random.Random) -> str:
    if code == "ALL":
        return rng.choice(["all of India", "India as a whole", "the all-India grid"])
    if code in R.REGIONS:
        name = R.REGIONS[code]
        return rng.choice([f"the {name}", f"the {name.lower()}", f"the {name} ({code})"])
    e = R.ENTITY_BY_CODE[code]
    aliases = [a for a in e.aliases if a != e.name and len(a) <= 20 and "(" not in a and "_" not in a]
    return rng.choice(aliases) if aliases and rng.random() < 0.3 else e.name


def number_answer(value: float, unit: str) -> dict:
    a, r = TOLERANCE.get(unit, (0.051, 5e-4))
    return {"kind": "number", "value": value, "unit": unit, "abs_tol": a, "rel_tol": r, "display": fmt_num(value)}


# --------------------------------------------------------------------------- sampling helpers

class Generator:
    def __init__(self, conn, seed: int = 7, dev_percent: int = 30):
        self.conn = conn
        self.seed = seed
        self.rng = random.Random(seed)
        self.dev_percent = dev_percent
        rows = conn.execute(
            "SELECT report_date, file_id, file_format FROM psp.raw_file WHERE is_current AND report_date IS NOT NULL"
        ).fetchall()
        self.docs = {d: (fid, fmt) for d, fid, fmt in rows}
        self.dates = sorted(d for d in self.docs if d not in EXCLUDE_DATES)
        self.used: set[tuple] = set()
        self.units = dict(conn.execute("SELECT metric_code, unit FROM psp.dim_metric").fetchall())

    def split(self, key: str) -> str:
        h = int(hashlib.md5(f"{self.seed}|{key}".encode()).hexdigest(), 16) % 100
        return "dev" if h < self.dev_percent else "test"

    def stratified_dates(self, n: int, pool: list[dt.date] | None = None) -> list[dt.date]:
        by_year: dict[int, list[dt.date]] = defaultdict(list)
        for d in (pool if pool is not None else self.dates):
            by_year[d.year].append(d)
        for v in by_year.values():
            self.rng.shuffle(v)
        years, out, i = sorted(by_year), [], 0
        while len(out) < n and any(by_year.values()):
            y = years[i % len(years)]
            i += 1
            if by_year[y]:
                out.append(by_year[y].pop())
        return out

    def facts(self, dates: list[dt.date], metrics: list[str], levels: list[str]) -> dict[dt.date, list[tuple]]:
        rows = self.conn.execute(
            """SELECT f.report_date, g.geo_code, g.level, g.parent_code, g.entity_type, m.metric_code, m.unit, f.value,
                      f.file_id, rf.file_format
               FROM psp.fact_daily f JOIN psp.dim_geo g USING (geo_id) JOIN psp.dim_metric m USING (metric_id)
               JOIN psp.raw_file rf USING (file_id)
               WHERE f.report_date = ANY(%s) AND m.metric_code = ANY(%s) AND g.level = ANY(%s)""",
            (dates, metrics, levels),
        ).fetchall()
        out: dict[dt.date, list[tuple]] = defaultdict(list)
        for r in rows:
            out[r[0]].append(r)
        return out

    def base(self, qtype: str, question: str, d: dt.date | None, **kw) -> dict:
        rec = {"type": qtype, "question": question, "report_date": d.isoformat() if d else None,
               "split": self.split(d.isoformat() if d else question), "answerable": True, "needs_sql": False}
        rec.update(kw)
        return rec

    # --- lookups ---------------------------------------------------------------------
    def lookup(self, qtype: str, n: int, metric_weights: dict[str, int], levels: list[str], geo_ok, phrase) -> list[dict]:
        if n <= 0:
            return []
        dates = self.stratified_dates(n * 3)
        metrics = [m for m, w in metric_weights.items() if w > 0]
        pop = self.facts(dates, metrics, levels)
        out = []
        for d in dates:
            if len(out) >= n:
                break
            cands = [r for r in pop.get(d, []) if geo_ok(r) and (d, r[1], r[5]) not in self.used]
            if not cands:
                continue
            weights = [metric_weights[r[5]] for r in cands]
            r = self.rng.choices(cands, weights=weights)[0]
            _, geo, _level, _parent, _etype, metric, unit, value, file_id, fmt = r
            if value == 0 and self.rng.random() > 0.15:   # zeros are everywhere in a table: keep a few only
                continue
            self.used.add((d, geo, metric))
            q, answer = phrase(d, geo, metric, unit, value)
            evidence = {"labels": geo_labels(geo), "number": value if answer["kind"] == "number" else None,
                        "time": answer.get("hhmm"), "abs_tol": answer.get("abs_tol", 0), "rel_tol": answer.get("rel_tol", 0)}
            out.append(self.base(qtype, q, d, geo_code=geo, metric_code=metric, unit=unit, answer=answer,
                                 gold_doc_ids=[file_id], file_format=fmt, evidence=evidence,
                                 gold_sql=f"SELECT value FROM psp.v_daily WHERE report_date = '{d}' "
                                          f"AND geo_code = '{geo}' AND metric_code = '{metric}'"))
        return out

    def state_metric(self, n: int) -> list[dict]:
        def phrase(d, geo, metric, unit, value):
            t = self.rng.choice(STATE_TEMPLATES[metric])
            return t.format(geo=phrase_geo(geo, self.rng), date=phrase_date(d, self.rng)), number_answer(value, unit)
        return self.lookup("state_metric", n, STATE_WEIGHTS, ["entity"], lambda r: r[4] in QUESTION_ENTITY_TYPES, phrase)

    def region_metric(self, n: int) -> list[dict]:
        def phrase(d, geo, metric, unit, value):
            t = self.rng.choice(REGION_TEMPLATES[metric])
            return t.format(geo=phrase_geo(geo, self.rng), date=phrase_date(d, self.rng)), number_answer(value, unit)
        return self.lookup("region_metric", n, REGION_WEIGHTS, ["region", "country"], lambda r: True, phrase)

    def all_india_metric(self, n: int) -> list[dict]:
        def phrase(d, geo, metric, unit, value):
            return ALL_INDIA_TEMPLATES[metric].format(date=phrase_date(d, self.rng)), number_answer(value, unit)
        return self.lookup("all_india_metric", n, {m: 1 for m in ALL_INDIA_TEMPLATES}, ["country"], lambda r: True, phrase)

    def time_of_peak(self, n: int) -> list[dict]:
        def phrase(d, geo, metric, unit, value):
            t = self.rng.choice(TIME_TEMPLATES)
            return (t.format(geo=phrase_geo(geo, self.rng), date=phrase_date(d, self.rng)),
                    {"kind": "time", "hhmm": minutes_to_hhmm(value), "minutes": value})
        return self.lookup("time_of_peak", n, {"time_of_max_demand_min": 1}, ["region", "country"], lambda r: True, phrase)

    def argmax_state(self, n: int) -> list[dict]:
        out = []
        dates = self.stratified_dates(n * 2)
        pop = self.facts(dates, list(ARGMAX_TEMPLATES), ["entity"])
        for d in dates:
            if len(out) >= n:
                break
            metric = self.rng.choice(list(ARGMAX_TEMPLATES))
            region = self.rng.choice(list(R.REGIONS))
            rows = sorted((r for r in pop.get(d, []) if r[5] == metric and r[3] == region and r[4] in ("state", "ut")),
                          key=lambda r: -r[7])
            if len(rows) < 3 or rows[0][7] < rows[1][7] * 1.01:     # need a clear winner
                continue
            win = rows[0]
            q = ARGMAX_TEMPLATES[metric].format(region=REGION_NAMES[region], date=phrase_date(d, self.rng))
            labels = geo_labels(win[1])
            out.append(self.base("argmax_state", q, d, geo_code=region, metric_code=metric, unit=win[6],
                                 answer={"kind": "entity", "geo_code": win[1], "labels": labels, "value": win[7]},
                                 gold_doc_ids=[win[8]], file_format=win[9],
                                 evidence={"labels": labels, "number": win[7], "time": None, **dict(zip(("abs_tol", "rel_tol"), TOLERANCE[win[6]]))},
                                 gold_sql=f"SELECT geo_code FROM psp.v_state_daily WHERE report_date = '{d}' AND region = '{region}' "
                                          f"AND entity_type IN ('state','ut') ORDER BY {metric} DESC LIMIT 1"))
        return out

    def intraday(self, n: int) -> list[dict]:
        if n <= 0:
            return []
        days = [d for (d,) in self.conn.execute(
            "SELECT DISTINCT report_date FROM psp.fact_intraday ORDER BY 1").fetchall() if d not in EXCLUDE_DATES]
        out = []
        for d in self.stratified_dates(n * 2, days):
            if len(out) >= n:
                break
            metric = self.rng.choice(list(INTRADAY_TEMPLATES))
            slot = self.rng.randint(32, 68) if metric == "ts_solar_mw" else self.rng.randint(0, 95)
            row = self.conn.execute(
                """SELECT i.value, i.file_id, rf.file_format FROM psp.fact_intraday i JOIN psp.dim_metric m USING (metric_id)
                   JOIN psp.raw_file rf USING (file_id) WHERE i.report_date = %s AND i.slot = %s AND m.metric_code = %s""",
                (d, slot, metric)).fetchone()
            if not row or row[0] == 0:
                continue
            hhmm = minutes_to_hhmm(slot * 15)
            q = INTRADAY_TEMPLATES[metric].format(time=hhmm, date=phrase_date(d, self.rng))
            ans = number_answer(row[0], "MW")
            out.append(self.base("intraday", q, d, geo_code="ALL", metric_code=metric, unit="MW", answer=ans,
                                 gold_doc_ids=[row[1]], file_format=row[2],
                                 evidence={"labels": [f"{slot * 15 // 60}:{slot * 15 % 60:02d}"], "number": row[0], "time": None,
                                           "abs_tol": ans["abs_tol"], "rel_tol": ans["rel_tol"]},
                                 gold_sql=f"SELECT value FROM psp.fact_intraday JOIN psp.dim_metric USING (metric_id) "
                                          f"WHERE report_date = '{d}' AND slot = {slot} AND metric_code = '{metric}'"))
        return out

    # --- unanswerable ----------------------------------------------------------------
    def _states(self) -> list[str]:
        return [e.code for e in R.ENTITIES if e.entity_type == "state"]

    def unanswerable(self, counts: dict[str, int]) -> list[dict]:
        out = []
        abstain = {"kind": "abstain"}
        lo, hi = self.dates[0], self.dates[-1]
        have = set(self.docs)
        missing = [lo + dt.timedelta(days=i) for i in range((hi - lo).days + 1)]
        missing = [d for d in missing if d not in have and d not in EXCLUDE_DATES]
        self.rng.shuffle(missing)
        for d in missing[: counts.get("missing_date", 0)]:
            geo = self.rng.choice(self._states())
            metric = self.rng.choice(["max_demand_met_mw", "energy_met_mu"])
            q = self.rng.choice(STATE_TEMPLATES[metric]).format(geo=phrase_geo(geo, self.rng), date=phrase_date(d, self.rng))
            out.append(self.base("missing_date", q, d, answerable=False, geo_code=geo, metric_code=metric, answer=abstain,
                                 gold_doc_ids=[], note="no report for this date in the corpus"))
        for i in range(counts.get("out_of_range", 0)):
            d = (lo - dt.timedelta(days=self.rng.randint(30, 700))) if i % 2 == 0 else (hi + dt.timedelta(days=self.rng.randint(30, 300)))
            geo = self.rng.choice(self._states() + list(R.REGIONS))
            q = self.rng.choice(STATE_TEMPLATES["max_demand_met_mw"]).format(geo=phrase_geo(geo, self.rng), date=phrase_date(d, self.rng))
            out.append(self.base("out_of_range", q, d, answerable=False, geo_code=geo, metric_code="max_demand_met_mw",
                                 answer=abstain, gold_doc_ids=[], note="date outside the corpus"))
        for i, d in enumerate(self.stratified_dates(counts.get("not_reported_geo", 0))):
            geo = NOT_REPORTED_GEOS[i % len(NOT_REPORTED_GEOS)]
            q = self.rng.choice(STATE_TEMPLATES["max_demand_met_mw"]).format(geo=geo, date=phrase_date(d, self.rng))
            out.append(self.base("not_reported_geo", q, d, answerable=False, geo_code=None, metric_code="max_demand_met_mw",
                                 answer=abstain, gold_doc_ids=[self.docs[d][0]], note=f"{geo} is not in the PSP report"))
        for i, d in enumerate(self.stratified_dates(counts.get("not_reported_metric", 0))):
            t = NOT_REPORTED_METRIC_TEMPLATES[i % len(NOT_REPORTED_METRIC_TEMPLATES)]
            q = t.format(state=entity_name(self.rng.choice(self._states())), date=phrase_date(d, self.rng))
            out.append(self.base("not_reported_metric", q, d, answerable=False, geo_code=None, metric_code=None,
                                 answer=abstain, gold_doc_ids=[self.docs[d][0]], note="metric not in the PSP report"))
        return out

    # --- aggregates (multi-report; answered by the SQL tool once the router exists) ---
    def aggregate(self, n: int) -> list[dict]:
        if n <= 0:
            return []
        months = defaultdict(list)
        for d in self.dates:
            months[(d.year, d.month)].append(d)
        complete = [ym for ym, ds in months.items() if len(ds) == calendar.monthrange(*ym)[1]]
        mostly = [ym for ym, ds in months.items() if len(ds) >= 25]
        self.rng.shuffle(complete)
        self.rng.shuffle(mostly)
        out = []
        kinds = ["avg_max_demand", "total_energy", "peak_day"]
        for i in range(n):
            kind = kinds[i % 3]
            pool = complete if kind == "total_energy" else mostly
            if not pool:
                continue
            y, m = pool[(i // 3) % len(pool)]
            label = f"{calendar.month_name[m]} {y}"
            start, end = dt.date(y, m, 1), dt.date(y, m, calendar.monthrange(y, m)[1])
            if kind == "avg_max_demand":
                geo = self.rng.choice(["ALL", *R.REGIONS])
                v, cnt = self.conn.execute(
                    "SELECT avg(max_demand_met_mw), count(max_demand_met_mw) FROM psp.v_region_daily "
                    "WHERE region = %s AND report_date BETWEEN %s AND %s", (geo, start, end)).fetchone()
                if v is None:
                    continue
                q = f"What was the average maximum demand met in {phrase_geo(geo, self.rng)} during {label}?"
                ans = {"kind": "number", "value": float(v), "unit": "MW", "abs_tol": 1.0, "rel_tol": 5e-3, "display": fmt_num(round(float(v)))}
                sql_ = f"SELECT avg(max_demand_met_mw) FROM psp.v_region_daily WHERE region = '{geo}' AND report_date BETWEEN '{start}' AND '{end}'"
            elif kind == "total_energy":
                geo = self.rng.choice(self._states())
                v, cnt = self.conn.execute(
                    "SELECT sum(energy_met_mu), count(energy_met_mu) FROM psp.v_state_daily "
                    "WHERE geo_code = %s AND report_date BETWEEN %s AND %s", (geo, start, end)).fetchone()
                if v is None or cnt < calendar.monthrange(y, m)[1]:
                    continue
                q = f"What was the total energy met by {phrase_geo(geo, self.rng)} in {label}?"
                ans = {"kind": "number", "value": float(v), "unit": "MU", "abs_tol": 0.5, "rel_tol": 5e-3, "display": fmt_num(float(v))}
                sql_ = f"SELECT sum(energy_met_mu) FROM psp.v_state_daily WHERE geo_code = '{geo}' AND report_date BETWEEN '{start}' AND '{end}'"
            else:
                geo = "ALL"
                rows = self.conn.execute(
                    "SELECT report_date, max_demand_met_mw FROM psp.v_region_daily WHERE region = 'ALL' "
                    "AND report_date BETWEEN %s AND %s AND max_demand_met_mw IS NOT NULL ORDER BY 2 DESC LIMIT 2",
                    (start, end)).fetchall()
                if len(rows) < 2 or rows[0][1] == rows[1][1]:
                    continue
                q = f"On which day in {label} did all of India record its highest maximum demand met?"
                ans = {"kind": "date", "date": rows[0][0].isoformat(), "value": rows[0][1]}
                sql_ = (f"SELECT report_date FROM psp.v_region_daily WHERE region = 'ALL' AND report_date BETWEEN '{start}' "
                        f"AND '{end}' ORDER BY max_demand_met_mw DESC LIMIT 1")
            rec = self.base("aggregate", q, None, needs_sql=True, geo_code=geo, aggregate_kind=kind, month=f"{y}-{m:02d}",
                            answer=ans, gold_doc_ids=[self.docs[d][0] for d in months[(y, m)]], gold_sql=sql_)
            rec["split"] = self.split(f"{y}-{m:02d}")
            out.append(rec)
        return out

    def parser_gap(self, n: int) -> list[dict]:
        rows = self.conn.execute(
            """SELECT DISTINCT rf.report_date, rf.file_id, rf.file_format FROM psp.raw_file rf
               JOIN psp.parse_issue pi USING (file_id)
               WHERE rf.is_current AND pi.code = 'missing_metric' AND pi.message LIKE '%%max_demand_met_mw%%'
               ORDER BY 1""").fetchall()
        out = []
        for d, fid, fmt in rows[:n]:
            q = f"What was the maximum demand met in all of India on {phrase_date(d, self.rng)}?"
            out.append(self.base("parser_gap", q, d, answerable=None, geo_code="ALL", metric_code="max_demand_met_mw",
                                 answer={"kind": "unknown"}, gold_doc_ids=[fid], file_format=fmt,
                                 note="the pipeline could not read this row; check any answer against the PDF by hand"))
        return out


def generate(conn, counts: dict[str, int] | None = None, seed: int = 7, dev_percent: int = 30) -> list[dict]:
    c = {**DEFAULT_COUNTS, **(counts or {})}
    g = Generator(conn, seed, dev_percent)
    if not g.dates:
        raise RuntimeError("no current reports in psp.raw_file")
    qs: list[dict] = []
    qs += g.state_metric(c["state_metric"])
    qs += g.region_metric(c["region_metric"])
    qs += g.all_india_metric(c["all_india_metric"])
    qs += g.time_of_peak(c["time_of_peak"])
    qs += g.argmax_state(c["argmax_state"])
    qs += g.intraday(c["intraday"])
    qs += g.unanswerable(c)
    qs += g.aggregate(c["aggregate"])
    qs += g.parser_gap(c["parser_gap"])
    prefix = {"state_metric": "st", "region_metric": "rg", "all_india_metric": "ai", "time_of_peak": "tm", "argmax_state": "am",
              "intraday": "id", "missing_date": "md", "out_of_range": "oo", "not_reported_geo": "ng", "not_reported_metric": "nm",
              "aggregate": "ag", "parser_gap": "pg"}
    seen: dict[str, int] = defaultdict(int)
    for q in qs:
        seen[q["type"]] += 1
        q["qid"] = f"{prefix[q['type']]}{seen[q['type']]:04d}"
    return qs


def from_handwritten(conn, rows: list[dict], seed: int = 7, dev_percent: int = 30) -> list[dict]:
    """Questions you write yourself (CSV: question, report_date, geo_code, metric_code). The gold value still
    comes from SQL. Use metric_code 'abstain' for questions the reports cannot answer."""
    g = Generator(conn, seed, dev_percent)
    out = []
    for i, r in enumerate(rows, 1):
        q = r["question"].strip()
        d = dt.date.fromisoformat(r["report_date"].strip()) if (r.get("report_date") or "").strip() else None
        geo = (r.get("geo_code") or "").strip() or None
        metric = (r.get("metric_code") or "").strip()
        if metric in ("", "abstain"):
            rec = g.base("handwritten_unanswerable", q, d, answerable=False, geo_code=geo, metric_code=None,
                         answer={"kind": "abstain"}, gold_doc_ids=[])
        else:
            row = conn.execute("SELECT value, unit, file_id, file_format FROM psp.v_daily "
                               "WHERE report_date = %s AND geo_code = %s AND metric_code = %s", (d, geo, metric)).fetchone()
            if row is None:
                raise ValueError(f"line {i}: the warehouse has no {metric} for {geo} on {d}")
            value, unit, fid, fmt = row
            ans = ({"kind": "time", "hhmm": minutes_to_hhmm(value), "minutes": value} if unit == "min_of_day"
                   else number_answer(value, unit))
            rec = g.base("handwritten", q, d, geo_code=geo, metric_code=metric, unit=unit, answer=ans, gold_doc_ids=[fid],
                         file_format=fmt, evidence={"labels": geo_labels(geo), "number": value if ans["kind"] == "number" else None,
                                                    "time": ans.get("hhmm"), "abs_tol": ans.get("abs_tol", 0), "rel_tol": ans.get("rel_tol", 0)},
                         gold_sql=f"SELECT value FROM psp.v_daily WHERE report_date = '{d}' AND geo_code = '{geo}' AND metric_code = '{metric}'")
        rec["qid"] = f"hw{i:04d}"
        out.append(rec)
    return out


def save(questions: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps({"qid": q["qid"], **{k: v for k, v in q.items() if k != "qid"}}, ensure_ascii=False, default=str) + "\n")


def load(path: Path, split: str | None = None, types: tuple[str, ...] | None = None) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            if (split is None or split == "all" or q["split"] == split) and (types is None or q["type"] in types):
                out.append(q)
    return out
