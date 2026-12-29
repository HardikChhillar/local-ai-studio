import pytest

from app.tools.calc import calculate
from app.tools.units import convert


@pytest.mark.parametrize("expr,expected", [("2+3*4", 14), ("(1.5+2.5)*2", 8), ("2**10", 1024), ("-5+10", 5), ("7//2", 3)])
def test_calculate_ok(expr, expected):
    assert calculate(expr) == expected


@pytest.mark.parametrize("bad", ["", "   ", "1/0", "__import__('os')", "2**1000", "a+1", "1+", "x" * 300, "10**10**10"])
def test_calculate_rejects(bad):
    with pytest.raises(ValueError):
        calculate(bad)


def test_convert():
    assert convert(10, "ft", "m") == pytest.approx(3.048)
    assert convert(1, "m3", "l") == pytest.approx(1000)
    assert convert(2, "sqm", "ft2") == pytest.approx(21.5278, rel=1e-3)
    assert convert(1, "t", "kg") == 1000


def test_convert_rejects():
    with pytest.raises(ValueError):
        convert(1, "m", "kg")
    with pytest.raises(ValueError):
        convert(1, "parsec", "m")
    with pytest.raises(ValueError):
        convert(float("nan"), "m", "ft")
