import datetime as dt

import pytest

from gridrag.query import parse_query
from gridrag.text import find_dates, fmt_num, numbers_in, time_in, tokenize

D = dt.date(2021, 3, 5)


@pytest.mark.parametrize("text", ["5 March 2021", "March 5, 2021", "05/03/2021", "2021-03-05", "5th March 2021",
                                  "05.03.2021", "5 Mar 2021", "05-Mar-2021", "on 5th of March 2021"])
def test_date_formats(text):
    assert [d for _, _, d in find_dates(f"What happened {text}?")] == [D]


@pytest.mark.parametrize("text", ["Energy Met (MU) 1785.3", "49.9 - 50.05", "diversity 1.010", "0/ 0", "OD 12.5.3"])
def test_numbers_are_not_dates(text):
    assert find_dates(text) == []


def test_tokens_normalise_dates_and_numbers():
    assert tokenize("05.03.2021") == tokenize("5 March 2021") == tokenize("March 5th, 2021") == ["5", "march", "2021"]
    assert tokenize("Energy Met 1785.30 MW 007") == ["energy", "met", "1785.3", "mw", "7"]


def test_number_and_time_helpers():
    assert fmt_num(1376.7138671875) == "1376.714" and fmt_num(13997.0) == "13997" and fmt_num(-0.0001) == "0"
    assert {8031, 142.89, -3.14, 1234.5} <= set(numbers_in("Bihar | 8031 | 0 | 142.89 | -3.14 | 0/ 0 | 1,234.5"))
    assert time_in("NR = 22:24; WR = 9:05", "09:05") and time_in("x 22:24", "22:24")
    assert not time_in("122:24", "22:24")


def test_parse_query_lookup():
    q = parse_query("What was the maximum demand met in UP on 5 March 2021?")
    assert q.dates == [D] and q.geos == ["UP"] and "max_demand_met_mw" in q.metrics and not q.needs_sql


def test_parse_query_geographies():
    assert parse_query("energy met in the North-Eastern Region on 2021-03-05").geos == ["NER"]
    assert parse_query("energy met in the Eastern Region").geos == ["ER"]
    assert parse_query("what is going up in Orissa and Madhya Pradesh").geos == ["OD", "MP"]
    assert parse_query("Jammu & Kashmir demand").geos == ["JK"]
    assert parse_query("solar in all of India").geos == ["ALL"]


def test_parse_query_aggregate_and_clock_time():
    q = parse_query("What was the average maximum demand met in all of India during October 2023?")
    assert q.months == [(dt.date(2023, 10, 1), dt.date(2023, 10, 31))] and q.aggregate and q.needs_sql and not q.dates
    q = parse_query("What was all-India solar generation at 13:00 on 26 May 2026?")
    assert q.time_of_day == "13:00" and q.dates == [dt.date(2026, 5, 26)] and not q.aggregate
