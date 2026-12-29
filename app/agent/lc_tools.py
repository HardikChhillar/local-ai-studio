"""LangChain tool wrappers. Each is a thin, validated layer over plain Python functions."""
import json

from langchain_core.tools import tool

from app.services import container, document_service
from app.tools import boq as boq_mod
from app.tools.calc import calculate as _calc
from app.tools.units import convert as _convert


def _err(e: Exception) -> str:
    return f"TOOL_ERROR: {e}"


@tool
def calculate(expression: str) -> str:
    """Evaluate an arithmetic expression such as '(12.5*3.2)+4'. Use for ALL maths."""
    try:
        return str(_calc(expression))
    except ValueError as e:
        return _err(e)


@tool
def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    """Convert a value between units, e.g. ft to m, ft2 to m2, ft3 to m3, kg to t."""
    try:
        return f"{_convert(value, from_unit, to_unit)} {to_unit}"
    except ValueError as e:
        return _err(e)


@tool
def boq_search(query: str, top_k: int = 3) -> str:
    """Find the closest sample BOQ activities for a description. Returns code, unit, sample rate and similarity score."""
    try:
        return json.dumps(container.get_matcher().match(query, top_k=min(max(top_k, 1), 10)))
    except (ValueError, boq_mod.BoqError) as e:
        return _err(e)


@tool
def boq_estimate(activity_code: str, formula: str, dimensions: dict[str, float], wastage_percent: float = 0.0) -> str:
    """Compute quantity and cost for a BOQ activity.
    formula is one of: area_rect(length,width), wall_area(length,height,[openings_area]),
    volume_box(length,width,height), cylinder_volume(diameter,height), linear(length), count(count).
    Dimensions are in metres. Rates are SAMPLE data."""
    try:
        return json.dumps(boq_mod.estimate(container.get_matcher(), activity_code, formula, dimensions, wastage_percent))
    except (ValueError, boq_mod.BoqError) as e:
        return _err(e)


@tool
def search_documents(question: str) -> str:
    """Search the user's uploaded documents and return the most relevant excerpts with file names and pages."""
    try:
        hits = document_service.search(question)
    except Exception as e:  # embedder missing etc.
        return _err(e)
    hits = [h for h in hits if h["score"] >= 0.25]
    return json.dumps(hits) if hits else "No relevant passages found in the uploaded documents."


ALL_TOOLS = [calculate, convert_units, boq_search, boq_estimate, search_documents]
RESEARCH_TOOLS = [boq_search, search_documents]
