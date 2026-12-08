import json

import pytest
from openai import OpenAIError

import airport_lookup
from chat import (
    AirportMention,
    ChatSession,
    GroundedAnswer,
    _HISTORY_LIMIT,
    _INVALID,
    _NO_AIRPORT,
    _NO_MATCH,
)


KSFO = {
    "code": "KSFO",
    "name": "San Francisco International Airport",
    "municipality": "San Francisco",
    "frequency_mhz": 125.35,
    "home_link": "http://www.flysfo.com/",
    "altitude": 13,
}
KSEA = {
    "code": "KSEA",
    "name": "Seattle Tacoma International Airport",
    "municipality": "Seattle",
    "frequency_mhz": 119.2,
    "home_link": "",
    "altitude": 433,
}


@pytest.fixture(autouse=True)
def airports(monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    airport_lookup.AIRPORTS = [KSFO, KSEA, {"code": "KDEN", "name": "Denver International Airport"}]
    yield
    airport_lookup.AIRPORTS = []


class _Parsed:
    def __init__(self, value, status="completed"):
        self.status = status
        self.output = []
        self.output_parsed = value


class _Client:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []
        self.responses = self

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def _mention(kind, value):
    return _Parsed(AirportMention(search_type=kind, search_value=value))


def _answer(text):
    return _Parsed(GroundedAnswer(answer=text))


def test_follow_up_reuses_the_current_airport_and_passes_history():
    client = _Client(
        [
            _mention("code", "ksfo"),
            _answer("The frequency to contact KSFO is 125.35."),
            _mention("none", ""),
            _answer("It is in San Francisco."),
        ]
    )
    session = ChatSession()

    first = session.reply("What frequency can I contact KSFO on?", client=client)
    second = session.reply("What municipality is it in?", client=client)

    assert first == "The frequency to contact KSFO is 125.35."
    assert second == "It is in San Francisco."
    assert session.airport == KSFO
    assert session.history == [
        {"role": "user", "content": "What frequency can I contact KSFO on?"},
        {"role": "assistant", "content": first},
        {"role": "user", "content": "What municipality is it in?"},
        {"role": "assistant", "content": second},
    ]
    assert [call["text_format"] for call in client.calls] == [
        AirportMention,
        GroundedAnswer,
        AirportMention,
        GroundedAnswer,
    ]
    assert all("tools" not in call and "tool_choice" not in call for call in client.calls)

    grounded = json.loads(client.calls[3]["input"][1]["content"])
    assert grounded["airport"] == KSFO
    assert grounded["question"] == "What municipality is it in?"
    assert grounded["history"] == session.history[:2]
    assert "frequency_mhz" in grounded["airport"]
    assert grounded["airport"]["home_link"] == "http://www.flysfo.com/"


def test_naming_a_new_airport_switches_the_record(monkeypatch):
    calls = []

    def spy(code):
        calls.append(code)
        return get_real(code)

    get_real = airport_lookup.get_airport_by_code
    monkeypatch.setattr("chat.get_airport_by_code", spy)
    client = _Client(
        [
            _mention("code", "KSFO"),
            _answer("KSFO is in San Francisco."),
            _mention("code", "KSEA"),
            _answer("KSEA is in Seattle."),
            _mention("none", "KSFO"),
            _answer("The frequency is 119.2."),
        ]
    )
    session = ChatSession()
    session.reply("Tell me about KSFO", client=client)
    session.reply("What municipality is KSEA in?", client=client)
    session.reply("What frequency can I contact it on?", client=client)

    assert calls == ["KSFO", "KSEA"]
    assert session.airport == KSEA
    last = json.loads(client.calls[-1]["input"][1]["content"])
    assert last["airport"]["code"] == "KSEA"
    assert last["history"][-1]["content"] == "KSEA is in Seattle."


def test_name_lookup_and_random_choice_select_one_record(monkeypatch):
    chosen = {}

    def choose(matches):
        chosen["codes"] = [record["code"] for record in matches]
        return matches[0]

    monkeypatch.setattr("chat.random.choice", choose)
    airport_lookup.AIRPORTS = [
        {"code": "JFK", "name": "New York John F Kennedy", "municipality": "New York"},
        {"code": "LGA", "name": "New York LaGuardia", "municipality": "New York"},
    ]
    client = _Client([_mention("name", "new york"), _answer("JFK is in New York.")])
    session = ChatSession()
    assert session.reply("Tell me about New York", client=client) == "JFK is in New York."
    assert chosen["codes"] == ["JFK", "LGA"]
    assert session.airport["code"] == "JFK"


def test_unknown_airport_does_not_replace_the_current_one():
    client = _Client(
        [
            _mention("code", "KSFO"),
            _answer("KSFO altitude is 13."),
            _mention("code", "ZZZ"),
        ]
    )
    session = ChatSession()
    session.reply("Tell me about KSFO", client=client)
    before = list(session.history)
    assert session.reply("Tell me about ZZZ", client=client) == _NO_MATCH
    assert session.airport == KSFO
    assert session.history == before
    assert len(client.calls) == 3


def test_follow_up_without_a_current_airport_does_not_guess():
    client = _Client([_mention("none", "")])
    session = ChatSession()
    assert session.reply("What municipality is it in?", client=client) == _NO_AIRPORT
    assert session.airport is None
    assert session.history == []
    assert len(client.calls) == 1


def test_failed_answer_does_not_update_state():
    client = _Client([_mention("code", "KSFO"), OpenAIError("down")])
    session = ChatSession()
    assert session.reply("What frequency can I contact KSFO on?", client=client) == _INVALID
    assert session.airport is None
    assert session.history == []


def test_invalid_mention_does_not_update_state():
    client = _Client([_Parsed({"search_type": "city", "search_value": "Paris"})])
    session = ChatSession()
    assert session.reply("What frequency can I contact KSFO on?", client=client) == _INVALID
    assert session.airport is None
    assert session.history == []


def test_empty_query_does_not_call_the_model_or_change_state():
    client = _Client([])
    session = ChatSession()
    session.airport = KSFO
    assert session.reply("   ", client=client) == _INVALID
    assert session.airport == KSFO
    assert session.history == []
    assert client.calls == []


def test_history_keeps_only_the_recent_turns():
    results = []
    for number in range((_HISTORY_LIMIT // 2) + 2):
        results.append(_mention("none", ""))
        results.append(_answer(f"Answer {number}"))
    client = _Client(results)
    session = ChatSession()
    session.airport = KSFO
    for number in range((_HISTORY_LIMIT // 2) + 2):
        session.reply(f"Question {number}", client=client)
    assert len(session.history) == _HISTORY_LIMIT
    assert session.history[0]["content"] == "Question 2"
    assert session.history[-1]["content"] == "Answer 5"
