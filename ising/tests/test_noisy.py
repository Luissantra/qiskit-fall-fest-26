"""Device-like execution: layout, folding, readout, TREX, ZNE and the compact Aer slice."""

import math
import warnings

import numpy as np
import pytest

from tfim import mitigation as mt
from tfim import noisy as nz
from tfim.exact import basis_state, z_expectations
from tfim.layout import heavy_hex_coords
from tfim.models import chain, coupling_graph
from tfim.trotter import FastTrotter

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def kingston():
    return nz.load_backend("FakeKingston")


def test_best_line_is_a_path_on_the_device(kingston):
    line = nz.best_line(kingston, 8)
    g = coupling_graph(kingston)
    assert len(set(line)) == 8
    assert all(g.has_edge(a, b) for a, b in zip(line, line[1:]))


def test_folding_multiplies_two_qubit_gates(kingston):
    line = nz.best_line(kingston, 4)
    dev = nz.to_device(nz.logical_circuits(chain(4), 1, 1, 2, 0.3, [2])[0], kingston, line)
    n = dev.count_ops()["cz"]
    assert nz.fold_two_qubit_gates(dev, 3).count_ops()["cz"] == 3 * n
    assert nz.fold_two_qubit_gates(dev, 5).count_ops()["cz"] == 5 * n


def test_readout_helpers():
    p = np.zeros(8)
    p[0] = 1
    assert nz.flip_distribution(p, np.array([1, 0, 1], bool))[0b101] == 1
    A = np.array([[[0.9, 0.2], [0.1, 0.8]]] * 3)
    q = nz.apply_readout(p, A)
    assert q.sum() == pytest.approx(1) and q[0] == pytest.approx(0.9 ** 3)


def test_ideal_device_run_reproduces_statevector(kingston):
    """Without noise, the full device path (layout, twirling, scheduling, TREX masks) returns the right physics."""
    lat, line = chain(5), nz.best_line(kingston, 5)
    sl = nz.DeviceSlice(kingston, line, readout=False)
    dev = nz.to_device(nz.logical_circuits(lat, 1, 0.8, 2, 0.3, [3])[0], kingston, line)
    cfg = nz.RunConfig(shots=20000, randomizations=8)
    sh = nz.execute(sl, dev, cfg, np.random.default_rng(0), ideal_gates=True)
    sl_ro = sl.readout_matrices()  # still the calibrated readout: undo it with TREX
    cal = nz.trex_calibration(sl, cfg, np.random.default_rng(1))
    z = mt.trex(sh.moments()[0], cal.moments()[0])
    ref = z_expectations(FastTrotter(lat, 1, 0.8).trajectory(basis_state(5), 2, 0.3, 3)[-1], 5)[0][0]
    assert np.allclose(z, ref, atol=0.04)
    assert sl_ro.shape == (5, 2, 2)


def test_extrapolation_models():
    lams = [1, 3, 5]
    assert mt.extrapolate(lams, [0.8, 0.6, 0.4], "linear") == pytest.approx(0.9)
    v = [0.9 * math.exp(-0.2 * l) for l in lams]
    assert mt.extrapolate(lams, v, "exponential") == pytest.approx(0.9, rel=1e-4)
    assert mt.extrapolate(lams, [1 - 0.1 * l ** 2 for l in lams], "richardson") == pytest.approx(1.0)


def test_heavy_hex_coordinates_put_neighbours_at_unit_distance(kingston):
    c = heavy_hex_coords(kingston)
    for a, b in coupling_graph(kingston).edge_list():
        assert math.dist(c[a], c[b]) == pytest.approx(1.0)
