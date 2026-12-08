import math

import httpx2
import pytest
from openai import APITimeoutError, AuthenticationError, OpenAIError, RateLimitError

import airport_lookup
from altitude_query import (
    AirportCode,
    AirportSearch,
    _INCOMPLETE,
    _INVALID,
    _NO_MATCH,
    answer_airport_query,
    get_altitude,
)


@pytest.fixture(autouse=True)
def airports(monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    airport_lookup.AIRPORTS = [
        {"code": "LAX", "name": "Los Angeles International", "altitude": 128},
        {"code": "DEN", "name": "Denver International", "altitude": 5434},
        {"code": "SEA", "name": "Seattle Tacoma", "altitude": 0},
        {"code": "BAD", "name": "Missing Altitude"},
        {"code": "STR", "name": "String Altitude", "altitude": "400"},
    ]
    yield
    airport_lookup.AIRPORTS = []


class _Parsed:
    def __init__(self, code, status="completed", output=None):
        self.status = status
        self.output = output or []
        self.output_parsed = code


class _Client:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.kwargs = None
        self.responses = self

    def parse(self, **kwargs):
        self.kwargs = kwargs
        if self.error is not None:
            raise self.error
        return self.result


def _request():
    return httpx2.Request("POST", "https://api.openai.com/v1/responses")


def _response():
    return httpx2.Response(401, request=_request())


def test_schema_requires_a_string_code():
    assert AirportCode(code="LAX").code == "LAX"
    with pytest.raises(Exception):
        AirportCode.model_validate({})
    with pytest.raises(Exception):
        AirportCode.model_validate({"code": None})


def test_returns_altitude_for_extracted_code_and_ignores_the_question():
    client = _Client(_Parsed(AirportCode(code="lax")))
    assert get_altitude("How is the weather and food at the airport?", client=client) == 128
    assert client.kwargs["text_format"] is AirportCode
    assert client.kwargs["model"] == "test-model"
    assert "tools" not in client.kwargs
    assert "tool_choice" not in client.kwargs
    assert client.kwargs["input"][0]["role"] == "system"
    assert client.kwargs["input"][1] == {
        "role": "user",
        "content": "How is the weather and food at the airport?",
    }


def test_uses_existing_code_lookup():
    calls = []

    def spy(code):
        calls.append(code)
        return [{"code": code, "altitude": 42}]

    import altitude_query

    original = altitude_query.get_airport_by_code
    altitude_query.get_airport_by_code = spy
    try:
        assert get_altitude("anything", client=_Client(_Parsed(AirportCode(code="  Den ")))) == 42
    finally:
        altitude_query.get_airport_by_code = original
    assert calls == ["  Den "]


def test_unknown_code_returns_none():
    assert get_altitude("anything", client=_Client(_Parsed(AirportCode(code="ZZZ")))) is None


def test_blank_extracted_code_returns_none():
    assert get_altitude("no code here", client=_Client(_Parsed(AirportCode(code="  ")))) is None


def test_accepts_a_dict_that_matches_the_schema():
    assert get_altitude("anything", client=_Client(_Parsed({"code": "den"}))) == 5434


def test_zero_altitude_is_returned():
    assert get_altitude("anything", client=_Client(_Parsed(AirportCode(code="SEA")))) == 0


@pytest.mark.parametrize(
    "code",
    ["BAD", "STR"],
)
def test_missing_or_non_numeric_altitude_returns_none(code):
    assert get_altitude("anything", client=_Client(_Parsed(AirportCode(code=code)))) is None


def test_non_finite_altitude_returns_none():
    airport_lookup.AIRPORTS = [{"code": "NAN", "altitude": math.nan}]
    assert get_altitude("anything", client=_Client(_Parsed(AirportCode(code="NAN")))) is None


def test_invalid_parsed_payload_returns_none():
    assert get_altitude("anything", client=_Client(_Parsed({"code": None}))) is None
    assert get_altitude("anything", client=_Client(_Parsed(None))) is None


def test_refusal_and_incomplete_output_return_none():
    refusal = _Parsed(
        AirportCode(code="LAX"),
        output=[type("Message", (), {"type": "message", "content": [type("Part", (), {"type": "refusal"})()]})()],
    )
    assert get_altitude("anything", client=_Client(refusal)) is None
    incomplete = _Parsed(AirportCode(code="LAX"), status="incomplete")
    assert get_altitude("anything", client=_Client(incomplete)) is None


@pytest.mark.parametrize(
    "error",
    [
        OpenAIError("down"),
        APITimeoutError(request=_request()),
        RateLimitError("limited", response=_response(), body=None),
        AuthenticationError("unauthorized", response=_response(), body=None),
    ],
)
def test_api_failures_return_none(error):
    assert get_altitude("What is the altitude of LAX?", client=_Client(error=error)) is None


def test_empty_query_does_not_call_the_api():
    client = _Client(_Parsed(AirportCode(code="LAX")))
    assert get_altitude("   ", client=client) is None
    assert get_altitude(None, client=client) is None
    assert client.kwargs is None


def test_missing_model_returns_none(monkeypatch):
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    client = _Client(_Parsed(AirportCode(code="LAX")))
    assert get_altitude("LAX", client=client) is None
    assert client.kwargs is None


def test_search_schema_accepts_only_code_or_name():
    assert AirportSearch(search_type="code", search_value="LAX").search_value == "LAX"
    with pytest.raises(Exception):
        AirportSearch.model_validate({"search_type": "city", "search_value": "Paris"})
    with pytest.raises(Exception):
        AirportSearch.model_validate({"search_type": "name"})


def test_code_search_returns_name_altitude_and_code():
    client = _Client(_Parsed(AirportSearch(search_type="code", search_value=" lax ")))
    assert answer_airport_query("How busy is it?", client=client) == (
        "Los Angeles International (LAX) has an altitude of 128."
    )
    assert client.kwargs["text_format"] is AirportSearch
    assert "tools" not in client.kwargs
    assert "tool_choice" not in client.kwargs


def test_name_search_dispatches_to_name_lookup(monkeypatch):
    calls = []

    def spy(name):
        calls.append(name)
        return [{"code": "DEN", "name": "Denver International", "altitude": 5434}]

    monkeypatch.setattr("altitude_query.get_airport_by_name", spy)
    text = answer_airport_query(
        "denver",
        client=_Client(_Parsed(AirportSearch(search_type="name", search_value="denver international"))),
    )
    assert calls == ["denver international"]
    assert text == "Denver International (DEN) has an altitude of 5434."


def test_multiple_matches_use_the_random_choice(monkeypatch):
    airport_lookup.AIRPORTS = [
        {"code": "JFK", "name": "New York John F Kennedy", "altitude": 13},
        {"code": "LGA", "name": "New York LaGuardia", "altitude": 21},
    ]
    seen = {}

    def choose(matches):
        seen["codes"] = [record["code"] for record in matches]
        return matches[1]

    monkeypatch.setattr("altitude_query.random.choice", choose)
    text = answer_airport_query(
        "new york",
        client=_Client(_Parsed(AirportSearch(search_type="name", search_value="new york"))),
    )
    assert seen["codes"] == ["JFK", "LGA"]
    assert text == "New York LaGuardia (LGA) has an altitude of 21."


def test_no_match_is_a_sentence():
    text = answer_airport_query(
        "unknown",
        client=_Client(_Parsed(AirportSearch(search_type="code", search_value="ZZZ"))),
    )
    assert text == _NO_MATCH


def test_invalid_llm_output_is_a_sentence():
    assert answer_airport_query("anything", client=_Client(_Parsed({"search_type": "city", "search_value": "Paris"}))) == _INVALID
    assert answer_airport_query("anything", client=_Client(_Parsed(None))) == _INVALID
    refusal = _Parsed(
        AirportSearch(search_type="code", search_value="LAX"),
        output=[type("Message", (), {"type": "message", "content": [type("Part", (), {"type": "refusal"})()]})()],
    )
    assert answer_airport_query("anything", client=_Client(refusal)) == _INVALID
    incomplete = _Parsed(AirportSearch(search_type="code", search_value="LAX"), status="incomplete")
    assert answer_airport_query("anything", client=_Client(incomplete)) == _INVALID


def test_answer_api_failure_is_a_sentence():
    assert answer_airport_query("LAX", client=_Client(error=OpenAIError("down"))) == _INVALID


def test_incomplete_record_is_a_sentence():
    text = answer_airport_query(
        "missing",
        client=_Client(_Parsed(AirportSearch(search_type="code", search_value="BAD"))),
    )
    assert text == _INCOMPLETE


def test_answer_empty_query_does_not_call_the_api():
    client = _Client(_Parsed(AirportSearch(search_type="code", search_value="LAX")))
    assert answer_airport_query("  ", client=client) == _INVALID
    assert client.kwargs is None
