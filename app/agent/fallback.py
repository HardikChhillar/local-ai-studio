"""Deterministic fallback for when the local model cannot call tools. It is ALWAYS labelled as such
in the API response; it is never presented as the LLM calling a tool."""
import json
import re

from app.services import container
from app.tools.calc import calculate
from app.tools.units import convert

_MATH = re.compile(r"^[\s\d.+\-*/%()^x×÷]+$")
_CONV = re.compile(r"convert\s+([\d.]+)\s*([a-z0-9^]+)\s+(?:to|into|in)\s+([a-z0-9^]+)", re.I)


def try_deterministic(message: str) -> dict | None:
    text = message.strip().rstrip("?=").strip()
    text = re.sub(r"^(what is|what's|calculate|compute)\s+", "", text, flags=re.I)
    try:
        if text and _MATH.match(text) and re.search(r"\d", text):
            expr = text.replace("^", "**").replace("x", "*").replace("×", "*").replace("÷", "/")
            val = calculate(expr)
            return {"tool": "calculate", "args": {"expression": expr}, "result": str(val),
                    "reply": f"{expr} = {val:g}"}
        m = _CONV.search(message)
        if m:
            v, f, t = float(m.group(1)), m.group(2), m.group(3)
            return {"tool": "convert_units", "args": {"value": v, "from_unit": f, "to_unit": t},
                    "result": str(convert(v, f, t)), "reply": f"{v:g} {f} = {convert(v, f, t):g} {t}"}
        if re.search(r"\bboq\b", message, re.I):
            q = re.sub(r"\bboq\b", "", message, flags=re.I).strip() or message
            res = container.get_matcher().match(q, top_k=3)
            lines = [f"{r['activity_code']} - {r['description']} ({r['unit']}, sample rate {r['rate']}, score {r['score']})"
                     for r in res["results"]]
            return {"tool": "boq_search", "args": {"query": q}, "result": json.dumps(res),
                    "reply": "Closest sample BOQ activities (demo rates):\n" + "\n".join(lines)}
    except ValueError as e:
        return {"tool": "error", "args": {}, "result": str(e), "reply": f"I could not compute that: {e}"}
    return None
