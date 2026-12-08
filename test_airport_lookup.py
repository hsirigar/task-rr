import math

import pytest

import airport_lookup
from airport_lookup import get_airport_by_code, get_airport_by_name, get_airports_within_radius


@pytest.fixture(autouse=True)
def airports():
    airport_lookup.AIRPORTS = [
        {"code": "LAX", "name": "Los Angeles International", "city": "Los Angeles"},
        {"code": "lax", "name": "Duplicate lax"},
        {"code": "JFK", "name": "New York John F Kennedy"},
        {"code": "LGA", "name": "New York LaGuardia"},
        {"code": "  ord ", "name": "  Chicago   O'Hare  "},
        {"code": "", "name": "Blank Code Airport"},
        {"code": "   ", "name": "Whitespace Code Airport"},
        {"name": "Missing Code Airport"},
        {"code": "NONAME"},
        {"code": None, "name": None},
        {"code": 123, "name": 456},
        "not-a-record",
        None,
    ]
    yield
    airport_lookup.AIRPORTS = []


def test_code_match_is_case_insensitive_and_returns_every_exact_match():
    matches = get_airport_by_code("lax")
    assert [record["name"] for record in matches] == [
        "Los Angeles International",
        "Duplicate lax",
    ]
    assert matches[0]["city"] == "Los Angeles"


def test_code_strips_whitespace_on_query_and_stored_value():
    assert get_airport_by_code("  ORD\n")[0]["name"] == "  Chicago   O'Hare  "


def test_code_empty_and_non_string_inputs_return_no_records():
    assert get_airport_by_code("") == []
    assert get_airport_by_code("   ") == []
    assert get_airport_by_code("\t\n") == []
    assert get_airport_by_code(None) == []
    assert get_airport_by_code(123) == []


def test_code_skips_missing_blank_and_non_string_fields():
    assert get_airport_by_code("NONAME") == [{"code": "NONAME"}]
    assert get_airport_by_code("Blank Code Airport") == []


def test_code_unknown_value_returns_no_records():
    assert get_airport_by_code("ZZZ") == []


def test_name_requires_every_query_word():
    matches = get_airport_by_name("new york")
    assert [record["code"] for record in matches] == ["JFK", "LGA"]
    assert get_airport_by_name("new york kennedy") == [
        {"code": "JFK", "name": "New York John F Kennedy"}
    ]
    assert get_airport_by_name("new york newark") == []


def test_name_is_case_insensitive_and_ignores_token_order():
    assert get_airport_by_name("  ANGELES   los ")[0]["code"] == "LAX"


def test_name_collapses_whitespace_in_stored_names():
    assert get_airport_by_name("chicago o'hare")[0]["code"] == "  ord "


def test_name_does_not_match_a_partial_token():
    assert get_airport_by_name("yorke") == []
    assert get_airport_by_name("ange") == []


def test_name_empty_and_non_string_inputs_return_no_records():
    assert get_airport_by_name("") == []
    assert get_airport_by_name("   ") == []
    assert get_airport_by_name(None) == []
    assert get_airport_by_name(["Los Angeles"]) == []


def test_name_skips_records_with_missing_or_non_string_names():
    airport_lookup.AIRPORTS = [
        {"code": "AAA"},
        {"code": "BBB", "name": "   "},
        {"code": "CCC", "name": None},
        {"code": "DDD", "name": "Real Name"},
    ]
    assert get_airport_by_name("real name") == [{"code": "DDD", "name": "Real Name"}]


def test_empty_or_invalid_corpus_returns_no_records():
    airport_lookup.AIRPORTS = []
    assert get_airport_by_code("LAX") == []
    assert get_airport_by_name("los angeles") == []

    airport_lookup.AIRPORTS = None
    assert get_airport_by_code("LAX") == []
    assert get_airport_by_name("los angeles") == []


def test_radius_uses_great_circle_miles_and_includes_the_boundary():
    airport_lookup.AIRPORTS = [
        {"code": "CENTER", "latitude_deg": 0, "longitude_deg": 0},
        {"code": "EAST", "latitude_deg": 0, "longitude_deg": 1},
        {"code": "FAR", "latitude_deg": 10, "longitude_deg": 10},
    ]
    assert [record["code"] for record in get_airports_within_radius(0, 0, 0)] == ["CENTER"]
    assert [record["code"] for record in get_airports_within_radius(0, 0, 69.1)] == [
        "CENTER",
        "EAST",
    ]
    assert [record["code"] for record in get_airports_within_radius(0, 0, 69.0)] == ["CENTER"]


def test_radius_crosses_the_antimeridian_and_treats_the_pole_as_one_point():
    airport_lookup.AIRPORTS = [
        {"code": "WEST", "latitude_deg": 0, "longitude_deg": 179.9},
        {"code": "EAST", "latitude_deg": 0, "longitude_deg": -179.9},
        {"code": "POLE", "latitude_deg": 90, "longitude_deg": 180},
    ]
    assert [record["code"] for record in get_airports_within_radius(0, -179.9, 14)] == [
        "WEST",
        "EAST",
    ]
    assert [record["code"] for record in get_airports_within_radius(0, -179.9, 10)] == ["EAST"]
    assert [record["code"] for record in get_airports_within_radius(90, 0, 0)] == ["POLE"]


def test_radius_skips_unusable_coordinates_and_rejects_bad_requests():
    airport_lookup.AIRPORTS = [
        {"code": "OK", "latitude_deg": " 1 ", "longitude_deg": "2"},
        {"code": "BLANK", "latitude_deg": "  ", "longitude_deg": 2},
        {"code": "RANGE", "latitude_deg": 95, "longitude_deg": 0},
        {"code": "TEXT", "latitude_deg": "north", "longitude_deg": 0},
        {"latitude_deg": 1, "longitude_deg": 2},
        "not-a-record",
    ]
    matches = get_airports_within_radius(1, 2, 1)
    assert [record.get("code") for record in matches] == ["OK", None]
    assert get_airports_within_radius(1, 2, -1) == []
    assert get_airports_within_radius(95, 0, 10) == []
    assert get_airports_within_radius(0, 0, math.nan) == []
    assert get_airports_within_radius(None, 0, 10) == []
