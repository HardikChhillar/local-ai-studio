"""Unit conversion for common construction units."""
import math

# factor = how many base units in 1 of this unit
_CATEGORIES = {
    "length": {"m": 1.0, "mm": 0.001, "cm": 0.01, "km": 1000.0, "ft": 0.3048, "in": 0.0254, "yd": 0.9144},
    "area": {"m2": 1.0, "cm2": 1e-4, "ft2": 0.09290304, "yd2": 0.83612736, "acre": 4046.8564224, "ha": 10000.0},
    "volume": {"m3": 1.0, "l": 0.001, "cm3": 1e-6, "ft3": 0.028316846592, "yd3": 0.764554857984},
    "mass": {"kg": 1.0, "g": 0.001, "t": 1000.0, "lb": 0.45359237},
}
_ALIASES = {"sqm": "m2", "m^2": "m2", "sqft": "ft2", "cum": "m3", "m^3": "m3", "cft": "ft3",
            "litre": "l", "liter": "l", "tonne": "t", "kgs": "kg", "meter": "m", "metre": "m",
            "feet": "ft", "foot": "ft", "inch": "in"}


def _norm(u: str) -> str:
    u = u.strip().lower()
    return _ALIASES.get(u, u)


def supported_units() -> dict[str, list[str]]:
    return {k: sorted(v) for k, v in _CATEGORIES.items()}


def convert(value: float, from_unit: str, to_unit: str) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Value must be a finite number.")
    f, t = _norm(from_unit), _norm(to_unit)
    for cat in _CATEGORIES.values():
        if f in cat and t in cat:
            return value * cat[f] / cat[t]
    known = {u for c in _CATEGORIES.values() for u in c}
    if f not in known or t not in known:
        raise ValueError(f"Unsupported unit. Supported: {supported_units()}")
    raise ValueError(f"Cannot convert between different quantity types: '{f}' -> '{t}'.")
