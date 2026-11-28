import numpy as np
import pytest

from qpes.analysis import curve_summary, harmonic_wavenumber
from qpes.cache import ResultCache, make_key
from qpes.units import HARTREE_TO_EV


def test_morse_curve_recovers_parameters():
    de, a, re = 0.17, 1.9, 0.741  # H2-like Morse potential (Ha, 1/A, A)
    r = np.linspace(0.4, 6.0, 400)
    e = de * (1 - np.exp(-a * (r - re))) ** 2 - de
    s = curve_summary(r, e, e_fragments=0.0, atoms=("H", "H"))
    assert s["r_e"] == pytest.approx(re, abs=1e-5)
    assert s["D_e_eV"] == pytest.approx(de * HARTREE_TO_EV, rel=1e-6)
    assert s["omega_e_cm"] == pytest.approx(harmonic_wavenumber(2 * de * a**2, "H", "H"), rel=1e-4)


def test_cache_roundtrip(tmp_path):
    c = ResultCache(tmp_path / "c.jsonl")
    k = make_key(a=1, b=[1, 2])
    assert c.get(k) is None
    c.put(k, {"a": 1}, {"e": -1.0})
    assert ResultCache(tmp_path / "c.jsonl").get(k) == {"e": -1.0}
    assert make_key(b=[1, 2], a=1) == k
