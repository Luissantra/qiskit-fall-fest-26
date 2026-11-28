import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import Statevector, SparsePauliOp
from qiskit.synthesis import LieTrotter, SuzukiTrotter

from tfim.models import chain, tfim_hamiltonian
from tfim.trotter import FastTrotter, schedule, trotter_circuit, two_qubit_gates
from tfim.exact import ExactEvolution, basis_state, z_expectations, bloch_vectors, half_chain_entropy

J, H = 1.0, 0.7


def test_hamiltonian_matches_tutorial_convention():
    lat = chain(3)
    op = tfim_hamiltonian(lat, J=1.0, h=0.5)
    ref = SparsePauliOp.from_list([("IZZ", -1), ("ZZI", -1), ("IIX", -0.5), ("IXI", -0.5), ("XII", -0.5)])
    assert op.simplify().equiv(ref.simplify())


@pytest.mark.parametrize("order", [1, 2, 4])
def test_fast_trotter_equals_qiskit_circuit(order):
    lat = chain(5)
    qc = trotter_circuit(lat, J, H, order, 0.3, 3, flips=(2,))
    ref = Statevector(qc).data
    fast = FastTrotter(lat, J, H).trajectory(basis_state(5, (2,)), order, 0.3, 3)[-1]
    assert np.allclose(ref, fast, atol=1e-10)


@pytest.mark.parametrize("order", [1, 2])
def test_matches_qiskit_product_formulas(order):
    """Our schedules equal Qiskit's LieTrotter / SuzukiTrotter on the same term ordering."""
    lat = chain(4)
    zz_first = tfim_hamiltonian(lat, J, H)
    # Qiskit's 2nd-order formula puts the *first* group outermost; we put X outermost.
    op = zz_first if order == 1 else SparsePauliOp.from_sparse_list(
        [("X", [i], -H) for i in range(4)] + [("ZZ", list(e), -J) for e in lat.edges], 4)
    synth = LieTrotter(reps=3) if order == 1 else SuzukiTrotter(order=2, reps=3)
    qc = QuantumCircuit(4)
    qc.append(PauliEvolutionGate(op, time=0.9, synthesis=synth), range(4))
    ours = trotter_circuit(lat, J, H, order, 0.3, 3)
    # Statevector(PauliEvolutionGate) would use the exact exponential: synthesise first
    qc = qc.decompose()
    assert np.isclose(abs(Statevector(qc).inner(Statevector(ours))), 1.0, atol=1e-10)


def test_second_order_costs_no_extra_two_qubit_gates():
    lat = chain(10)
    assert two_qubit_gates(lat, 2, 0.1, 20) == two_qubit_gates(lat, 1, 0.1, 20) == 20 * 9 * 2
    assert two_qubit_gates(lat, 4, 0.1, 20) == 5 * 20 * 9 * 2


@pytest.mark.parametrize("order,slope", [(1, 1), (2, 2), (4, 4)])
def test_trotter_error_scaling(order, slope):
    lat = chain(6)
    T = 2.0
    psi0 = basis_state(6)
    ex = ExactEvolution(lat, J, H).states(psi0, [T])[0]
    errs = []
    for n in (8, 16):
        psi = FastTrotter(lat, J, H).trajectory(psi0, order, T / n, n)[-1]
        errs.append(np.linalg.norm(psi - ex))
    assert np.log2(errs[0] / errs[1]) == pytest.approx(slope, abs=0.25)


def test_exact_paths_agree():
    lat = chain(8)
    psi0 = basis_state(8)
    t = np.linspace(0, 3, 7)
    ev = ExactEvolution(lat, J, H)
    a = ev.states(psi0, t)
    ev._eig = None
    b = ev.states(psi0, t)
    assert np.allclose(a, b, atol=1e-8)


def test_observable_helpers():
    n = 4
    psi = Statevector.from_label("+0+1").data  # qubit 0 = '1', qubit 1 = '+', 2 = '0', 3 = '+'
    z, zz = z_expectations(psi, n)
    assert np.allclose(z[0], [-1, 0, 1, 0])
    bl = bloch_vectors(psi, n)[0]
    assert np.allclose(bl[1], [1, 0, 0]) and np.allclose(bl[0], [0, 0, -1])
    assert half_chain_entropy(psi, n)[0] == pytest.approx(0, abs=1e-12)
    bell = (basis_state(2) + basis_state(2, (0, 1))) / np.sqrt(2)
    assert half_chain_entropy(bell, 2)[0] == pytest.approx(1.0)
