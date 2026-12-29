import pytest

from app.config import ROOT
from app.rag.embeddings import EmbedderUnavailable, HashingEmbedder
from app.tools import boq

CSV = ROOT / "data" / "sample_boq.csv"


@pytest.fixture(scope="module")
def df():
    return boq.load_dataset(CSV)


def test_dataset_loads_and_is_labelled_sample(df):
    assert len(df) >= 20
    assert df["note"].str.contains("SAMPLE").all()


def test_lexical_match_finds_slab_concrete(df):
    res = boq.BoqMatcher(df).match("concrete for slab", top_k=3)
    assert res["method"] == "lexical-keywords"
    assert "slab" in res["results"][0]["description"].lower()
    assert res["rates_are_sample_data"] is True


def test_match_with_embedder(df):
    res = boq.BoqMatcher(df, HashingEmbedder()).match("plaster for internal walls", top_k=2)
    assert res["method"].startswith("embeddings:")
    assert "plaster" in res["results"][0]["description"].lower()


def test_unit_mismatch_flag(df):
    res = boq.BoqMatcher(df).match("reinforced concrete slab", top_k=3, expected_unit="m2")
    assert all(r["unit_mismatch"] for r in res["results"] if r["unit"] != "m2")
    assert any("None of the top matches" in w for w in res["warnings"])


def test_embedder_failure_is_reported_not_hidden(df):
    class Broken:
        name = "broken"

        def embed(self, t):
            raise EmbedderUnavailable("no model")

    res = boq.BoqMatcher(df, Broken()).match("brick wall")
    assert res["method"] == "lexical-keywords" and res["warnings"]


@pytest.mark.parametrize("q", ["", "   "])
def test_match_rejects_empty(df, q):
    with pytest.raises(boq.BoqError):
        boq.BoqMatcher(df).match(q)


def test_quantity_formulas():
    assert boq.compute_quantity("area_rect", {"length": 5, "width": 4})[0] == 20
    assert boq.compute_quantity("volume_box", {"length": 5, "width": 4, "height": 0.15})[0] == pytest.approx(3.0)
    assert boq.compute_quantity("wall_area", {"length": 10, "height": 3, "openings_area": 4})[0] == 26
    assert boq.compute_quantity("cylinder_volume", {"diameter": 0.4, "height": 3})[0] == pytest.approx(0.37699, rel=1e-3)


@pytest.mark.parametrize("formula,dims", [
    ("nope", {}), ("area_rect", {"length": 5}), ("area_rect", {"length": -1, "width": 2}),
    ("area_rect", {"length": 1, "width": 2, "extra": 3}), ("wall_area", {"length": 1, "height": 1, "openings_area": 5}),
    ("area_rect", {"length": float("inf"), "width": 1}),
])
def test_quantity_validation(formula, dims):
    with pytest.raises(boq.BoqError):
        boq.compute_quantity(formula, dims)


def test_estimate_cost_is_quantity_times_rate(df):
    m = boq.BoqMatcher(df)
    r = boq.estimate(m, "SAMPLE-005", "volume_box", {"length": 5, "width": 4, "height": 0.15}, wastage_percent=10)
    rate = float(df[df.activity_code == "SAMPLE-005"].rate.iloc[0])
    assert r["quantity"] == pytest.approx(3.3)
    assert r["cost"] == pytest.approx(round(3.3 * rate, 2))
    assert r["rate_is_sample_data"] is True


def test_estimate_unit_mismatch_and_unknown_code(df):
    m = boq.BoqMatcher(df)
    with pytest.raises(boq.BoqError, match="Unit mismatch"):
        boq.estimate(m, "SAMPLE-005", "area_rect", {"length": 1, "width": 1})
    with pytest.raises(boq.BoqError, match="Unknown activity"):
        boq.estimate(m, "NOPE", "area_rect", {"length": 1, "width": 1})
    with pytest.raises(boq.BoqError):
        boq.estimate(m, "SAMPLE-007", "area_rect", {"length": 1, "width": 1}, wastage_percent=150)


def test_export_csv_and_xlsx(df):
    line = boq.estimate(boq.BoqMatcher(df), "SAMPLE-007", "area_rect", {"length": 2, "width": 3})
    body, mime, name = boq.export_lines([line], "csv")
    assert b"TOTAL" in body and name.endswith(".csv")
    body, _, name = boq.export_lines([line], "xlsx")
    assert body[:2] == b"PK" and name.endswith(".xlsx")
    with pytest.raises(boq.BoqError):
        boq.export_lines([], "csv")
