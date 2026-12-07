"""Rule-based query understanding: which dates, places and metrics a question is about.

Used for metadata filtering (retrieve only the report for the asked date) and, later, routing
(aggregate questions go to SQL). It is deterministic and testable; an LLM-based parser is a planned
ablation, because these rules were written by the same person who wrote the question templates.
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field

from gridrag.pipeline import R
from gridrag.text import find_dates, find_month_ranges


@dataclass
class QueryInfo:
    dates: list[dt.date] = field(default_factory=list)
    months: list[tuple[dt.date, dt.date]] = field(default_factory=list)
    geos: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    aggregate: bool = False
    time_of_day: str | None = None        # "13:00" when the question names a clock time

    @property
    def needs_sql(self) -> bool:
        return self.aggregate or (bool(self.months) and not self.dates)


def _geo_patterns() -> list[tuple[re.Pattern, str]]:
    pats: list[tuple[str, str, int]] = []
    for e in R.ENTITIES:
        for alias in {e.name, *e.aliases}:
            flags = 0 if (len(alias) <= 3 and alias.isupper()) else re.IGNORECASE
            pats.append((rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", e.code, flags))
    region_words = [
        (r"north[- ]?east(?:ern)?(?: region)?", "NER"), (r"northern(?: region)?", "NR"), (r"western(?: region)?", "WR"),
        (r"southern(?: region)?", "SR"), (r"eastern(?: region)?", "ER"), (r"all of india|india as a whole|all[- ]india|national(?: grid)?|whole country", "ALL"),
    ]
    pats += [(p, c, re.IGNORECASE) for p, c in region_words]
    pats += [(rf"(?<![A-Za-z]){c}(?![A-Za-z])", c, 0) for c in R.REGIONS]
    compiled = [(re.compile(p, f), c) for p, c, f in pats]
    # longest literal first so "North-Eastern" beats "Eastern" and "Madhya Pradesh" beats "MP"
    return sorted(compiled, key=lambda pc: -len(pc[0].pattern))


_GEO = None

METRIC_PATTERNS: list[tuple[str, str]] = [
    (r"evening peak", "demand_met_evening_peak_mw"),
    (r"shortage (?:during|at) (?:the )?max(?:imum)? demand", "shortage_at_max_demand_mw"),
    (r"peak shortage", "peak_shortage_mw"),
    (r"energy shortage|unserved energy", "energy_shortage_mu"),
    (r"(?:what|which) time|at what time|time of (?:the )?(?:max|peak)|when did .* (?:peak|max)", "time_of_max_demand_min"),
    (r"non[- ]?solar (?:hour|hr)", "peak_demand_nonsolar_hr_mw"),
    (r"solar (?:hour|hr)", "peak_demand_solar_hr_mw"),
    (r"(?:max(?:imum)?|peak) demand", "max_demand_met_mw"),
    (r"energy (?:was |is |were )?(?:met|consum\w*|supplied)|how much (?:energy|electricity)|million units|consum", "energy_met_mu"),
    (r"drawal schedule|scheduled drawal", "drawal_schedule_mu"),
    (r"over[- ]?drawal|under[- ]?drawal|\bod/ud\b", "od_ud_mu"),
    (r"solar", "solar_gen_mu"), (r"wind", "wind_gen_mu"), (r"hydro", "hydro_gen_mu"),
    (r"\bcoal\b", "gen_coal_mu"), (r"lignite", "gen_lignite_mu"), (r"nuclear", "gen_nuclear_mu"),
    (r"\bgas\b|naphtha|diesel", "gen_gas_mu"), (r"\bres\b|renewable", "gen_res_mu"),
    (r"\bfvi\b|frequency variation", "freq_fvi"), (r"frequency", "freq_pct_in_band"),
    (r"diversity factor", "diversity_factor_regional"), (r"outage", "gen_outage_total_mw"),
]
_AGG = re.compile(r"\b(average|mean|total|sum|cumulative|trend|over the month|during the month|in the month|"
                  r"which day|on which date|how many days|highest|lowest|record)\b", re.IGNORECASE)
_CLOCK = re.compile(r"(?<![\d.:/-])(\d{1,2}):(\d{2})(?:\s*(?:hrs?|h))?(?![\d])")


def parse_query(q: str) -> QueryInfo:
    global _GEO
    if _GEO is None:
        _GEO = _geo_patterns()
    info = QueryInfo()
    info.dates = sorted({d for _, _, d in find_dates(q)})
    info.months = find_month_ranges(q)
    taken: list[tuple[int, int]] = []
    hits: list[tuple[int, str]] = []
    for pat, code in _GEO:
        for m in pat.finditer(q):
            if any(s < m.end() and m.start() < e for s, e in taken):
                continue
            taken.append((m.start(), m.end()))
            hits.append((m.start(), code))
    info.geos = list(dict.fromkeys(code for _, code in sorted(hits)))
    low = q.lower()
    for pat, code in METRIC_PATTERNS:
        if re.search(pat, low) and code not in info.metrics:
            info.metrics.append(code)
    info.aggregate = bool(_AGG.search(q)) and not info.dates and bool(info.months)
    m = _CLOCK.search(q)
    if m and int(m.group(1)) < 24:
        info.time_of_day = f"{int(m.group(1))}:{m.group(2)}"
    return info
