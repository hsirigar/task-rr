"""Talk with the airport chatbot from the terminal."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from dotenv import load_dotenv

import airport_lookup
from chat import ChatSession

_ROOT = Path(__file__).parent
_DATA = _ROOT / "airports.json"


def main() -> int:
    records = _load_airports()
    if records is None:
        return 1

    load_dotenv(_ROOT / ".env")
    airport_lookup.AIRPORTS = records
    session = ChatSession()

    question = " ".join(sys.argv[1:]).strip()
    if question:
        print(session.reply(question))
        return 0

    print("Ask about an airport. Enter quit to stop.")
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in {"quit", "exit"}:
            return 0
        if not question:
            continue
        print(session.reply(question))


def _load_airports() -> list | None:
    try:
        with _DATA.open(encoding="utf-8") as handle:
            records = json.load(handle)
    except FileNotFoundError:
        print(f"Airport data was not found at {_DATA}.", file=sys.stderr)
        return None
    except json.JSONDecodeError:
        print(f"Airport data in {_DATA} is not valid JSON.", file=sys.stderr)
        return None
    except OSError as exc:
        print(f"Airport data could not be read: {exc.strerror or exc}.", file=sys.stderr)
        return None

    if not isinstance(records, list):
        print("Airport data must be a list of records.", file=sys.stderr)
        return None
    return records


if __name__ == "__main__":
    raise SystemExit(main())
