"""Construction BOQ helpers. All numbers come from explicit formulas, never from the LLM."""
import io
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from app.rag.embeddings import Embedder, EmbedderUnavailable
from app.tools.units import convert  # noqa: F401  (re-exported for convenience)

REQUIRED_COLUMNS = ["activity_code", "description", "unit", "rate"]
MAX_DIM = 1_000_000.0

# formula name -> (required params, unit of the result, human formula)
FORMULAS: dict[str, dict] = {
    "area_rect": {"params": ["length", "width"], "unit": "m2", "text": "length x width"},
    "wall_area": {"params": ["length", "height"], "optional": ["openings_area"], "unit": "m2",
                  "text": "length x height - openings_area"},
    "volume_box": {"params": ["length", "width", "height"], "unit": "m3", "text": "length x width x height"},
    "cylinder_volume": {"params": ["diameter", "height"], "unit": "m3", "text": "pi x (diameter/2)^2 x height"},
    "linear": {"params": ["length"], "unit": "m", "text": "length"},
    "count": {"params": ["count"], "unit": "nos", "text": "count"},
}
_STOP = {"the", "of", "and", "for", "to", "in", "on", "with", "a", "an", "at", "by", "is"}


class BoqError(ValueError):
    pass


def load_dataset(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        raise BoqError(f"BOQ dataset not found: {path}")
    df = pd.read_csv(path, dtype={"activity_code": str})
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise BoqError(f"BOQ dataset missing columns: {missing}")
    df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
    if df["rate"].isna().any() or (df["rate"] < 0).any():
        raise BoqError("BOQ dataset has invalid (non-numeric or negative) rates.")
    if "quantity_factor" not in df.columns:
        df["quantity_factor"] = 1.0
    df["quantity_factor"] = pd.to_numeric(df["quantity_factor"], errors="coerce").fillna(1.0)
    df["unit"] = df["unit"].astype(str).str.strip().str.lower()
    return df.reset_index(drop=True)


def _tokens(text: str) -> list[str]:
    toks = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]
    return [t[:-1] if len(t) > 3 and t.endswith("s") else t for t in toks]


def _lexical_scores(query: str, docs: list[str]) -> np.ndarray:
    vocab = {t: i for i, t in enumerate({t for d in docs + [query] for t in _tokens(d)})}

    def vec(s):
        v = np.zeros(len(vocab), dtype=np.float32)
        for t in _tokens(s):
            v[vocab[t]] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    q = vec(query)
    return np.array([vec(d) @ q for d in docs])


class BoqMatcher:
    def __init__(self, df: pd.DataFrame, embedder: Embedder | None = None):
        self.df = df
        self.embedder = embedder
        self._vecs: np.ndarray | None = None

    def _scores(self, query: str) -> tuple[np.ndarray, str, list[str]]:
        descs = self.df["description"].astype(str).tolist()
        if self.embedder is not None:
            try:
                if self._vecs is None:
                    self._vecs = self.embedder.embed(descs)
                q = self.embedder.embed([query])[0]
                return self._vecs @ q, f"embeddings:{self.embedder.name}", []
            except EmbedderUnavailable as e:
                warn = [f"Embeddings unavailable ({e}). Using plain keyword matching instead - results are less accurate."]
                return _lexical_scores(query, descs), "lexical-keywords", warn
        return _lexical_scores(query, descs), "lexical-keywords", []

    def match(self, query: str, top_k: int = 5, expected_unit: str | None = None) -> dict:
        if not query or not query.strip():
            raise BoqError("Query must not be empty.")
        if not 1 <= top_k <= 25:
            raise BoqError("top_k must be between 1 and 25.")
        scores, method, warnings = self._scores(query.strip())
        eu = expected_unit.strip().lower() if expected_unit else None
        results = []
        for i in np.argsort(-scores)[:top_k]:
            r = self.df.iloc[i]
            results.append({
                "activity_code": str(r["activity_code"]), "description": str(r["description"]),
                "unit": r["unit"], "rate": float(r["rate"]), "quantity_factor": float(r["quantity_factor"]),
                "score": round(float(scores[i]), 4),
                "unit_mismatch": bool(eu and r["unit"] != eu),
                "note": str(r.get("note", "")) if "note" in self.df.columns else "",
            })
        if eu and results and all(x["unit_mismatch"] for x in results):
            warnings.append(f"None of the top matches use the unit '{eu}'. Check the activity or the unit.")
        return {"query": query, "method": method, "warnings": warnings,
                "rates_are_sample_data": True, "results": results}

    def get(self, code: str) -> dict:
        row = self.df[self.df["activity_code"].str.lower() == code.strip().lower()]
        if row.empty:
            raise BoqError(f"Unknown activity code '{code}'.")
        return row.iloc[0].to_dict()


def _check_dim(name: str, v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise BoqError(f"'{name}' must be a finite number.")
    if v < 0 or v > MAX_DIM:
        raise BoqError(f"'{name}' must be between 0 and {MAX_DIM:g}.")
    return float(v)


def compute_quantity(formula: str, dims: dict[str, float]) -> tuple[float, str]:
    spec = FORMULAS.get(formula)
    if spec is None:
        raise BoqError(f"Unknown formula '{formula}'. Available: {sorted(FORMULAS)}")
    missing = [p for p in spec["params"] if p not in dims]
    if missing:
        raise BoqError(f"Formula '{formula}' needs: {spec['params']} (missing {missing}).")
    allowed = set(spec["params"]) | set(spec.get("optional", []))
    extra = set(dims) - allowed
    if extra:
        raise BoqError(f"Unexpected parameters for '{formula}': {sorted(extra)}")
    d = {k: _check_dim(k, v) for k, v in dims.items()}
    if formula == "area_rect":
        q = d["length"] * d["width"]
    elif formula == "wall_area":
        q = d["length"] * d["height"] - d.get("openings_area", 0.0)
        if q < 0:
            raise BoqError("openings_area is larger than the wall area.")
    elif formula == "volume_box":
        q = d["length"] * d["width"] * d["height"]
    elif formula == "cylinder_volume":
        q = math.pi * (d["diameter"] / 2) ** 2 * d["height"]
    elif formula == "linear":
        q = d["length"]
    else:
        q = d["count"]
    return q, spec["text"]


def estimate(matcher: BoqMatcher, activity_code: str, formula: str, dims: dict[str, float],
             wastage_percent: float = 0.0, apply_quantity_factor: bool = False) -> dict:
    row = matcher.get(activity_code)
    if not 0 <= wastage_percent <= 100:
        raise BoqError("wastage_percent must be between 0 and 100.")
    base, text = compute_quantity(formula, dims)
    result_unit = FORMULAS[formula]["unit"]
    if result_unit != row["unit"]:
        raise BoqError(f"Unit mismatch: formula '{formula}' gives {result_unit} but activity "
                       f"{row['activity_code']} is priced per {row['unit']}.")
    factor = float(row["quantity_factor"]) if apply_quantity_factor else 1.0
    qty = base * (1 + wastage_percent / 100.0) * factor
    rate = float(row["rate"])
    return {
        "activity_code": str(row["activity_code"]), "description": str(row["description"]),
        "unit": row["unit"], "formula": f"{formula}: {text}", "dimensions": dims,
        "base_quantity": round(base, 4), "wastage_percent": wastage_percent,
        "quantity_factor_applied": factor, "quantity": round(qty, 4),
        "rate": rate, "cost": round(qty * rate, 2), "rate_is_sample_data": True,
    }


def export_lines(lines: list[dict], fmt: str) -> tuple[bytes, str, str]:
    if not lines:
        raise BoqError("Nothing to export.")
    df = pd.DataFrame(lines)
    df["dimensions"] = df["dimensions"].astype(str) if "dimensions" in df else ""
    total = pd.DataFrame([{"description": "TOTAL (sample rates)", "cost": round(float(df["cost"].sum()), 2)}])
    df = pd.concat([df.astype(object), total.astype(object)], ignore_index=True)
    if fmt == "csv":
        return df.to_csv(index=False).encode(), "text/csv", "boq_estimate.csv"
    if fmt == "xlsx":
        buf = io.BytesIO()
        df.to_excel(buf, index=False, sheet_name="BOQ")
        return (buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                "boq_estimate.xlsx")
    raise BoqError("Format must be 'csv' or 'xlsx'.")
