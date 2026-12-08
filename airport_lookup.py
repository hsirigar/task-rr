"""Deterministic lookups over an in-memory list of airport records.

Records are dicts. Code and name lookups read those fields. The radius lookup
reads ``latitude_deg`` and ``longitude_deg``. Assign the corpus to ``AIRPORTS``
before calling a lookup.
"""

from __future__ import annotations

import math
from typing import Any

# IUGG mean Earth radius. One international mile is exactly 1.609344 km.
_EARTH_RADIUS_MILES = 6371.0088 / 1.609344
# Drops pole and antimeridian noise from floating-point trigonometry. 1e-6 miles is about 1.6 mm.
_DISTANCE_EPSILON_MILES = 1e-6

AIRPORTS: list[dict[str, Any]] = []


def get_airport_by_code(code: str) -> list[dict[str, Any]]:
    """Return every record whose code equals ``code``.

    Comparison is case-insensitive and ignores leading and trailing whitespace.
    An empty, blank, or non-string query returns no records. Records with a
    missing, blank, or non-string code are skipped.
    """
    needle = _normalized(code)
    if needle is None:
        return []

    matches: list[dict[str, Any]] = []
    for record in _records():
        stored = _normalized(record.get("code"))
        if stored is not None and stored == needle:
            matches.append(record)
    return matches


def get_airport_by_name(name: str) -> list[dict[str, Any]]:
    """Return every record whose name contains all query words.

    Words are whitespace-separated tokens compared case-insensitively.
    Every query token must appear as its own token in the airport name.
    Order does not matter, and the name may contain extra words. An empty,
    blank, or non-string query returns no records. Records with a missing,
    blank, or non-string name are skipped.
    """
    query = _normalized(name)
    if query is None:
        return []
    needed = set(_tokens(query))
    if not needed:
        return []

    matches: list[dict[str, Any]] = []
    for record in _records():
        stored = _normalized(record.get("name"))
        if stored is None:
            continue
        if needed <= set(_tokens(stored)):
            matches.append(record)
    return matches


def get_airports_within_radius(
    latitude: float,
    longitude: float,
    radius_miles: float,
) -> list[dict[str, Any]]:
    """Return every record within ``radius_miles`` of the given point.

    Distance is the great-circle distance on a sphere with radius 6371.0088 km,
    computed with the haversine formula. A record on the boundary is included.
    Results follow the order of ``AIRPORTS``. An unusable center, a negative or
    non-finite radius, or a record with missing or out-of-range coordinates
    produces no match for that input or record.
    """
    center_lat = _degrees(latitude, -90, 90)
    center_lon = _degrees(longitude, -180, 180)
    radius = _finite_number(radius_miles)
    if center_lat is None or center_lon is None or radius is None or radius < 0:
        return []

    matches: list[dict[str, Any]] = []
    for record in _records():
        lat = _degrees(record.get("latitude_deg"), -90, 90)
        lon = _degrees(record.get("longitude_deg"), -180, 180)
        if lat is None or lon is None:
            continue
        if _distance_miles(center_lat, center_lon, lat, lon) <= radius:
            matches.append(record)
    return matches


def _distance_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    haversine = (
        math.sin(d_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    )
    haversine = min(1.0, max(0.0, haversine))
    central_angle = 2 * math.atan2(math.sqrt(haversine), math.sqrt(1 - haversine))
    distance = _EARTH_RADIUS_MILES * central_angle
    if distance < _DISTANCE_EPSILON_MILES:
        return 0.0
    return distance


def _degrees(value: Any, low: float, high: float) -> float | None:
    number = _finite_number(value)
    if number is None or number < low or number > high:
        return None
    return number


def _finite_number(value: Any) -> float | None:
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    return float(value)


def _records() -> list[dict[str, Any]]:
    if not isinstance(AIRPORTS, list):
        return []
    return [record for record in AIRPORTS if isinstance(record, dict)]


def _normalized(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    if not text:
        return None
    return text.casefold()


def _tokens(normalized: str) -> list[str]:
    return normalized.split(" ")
