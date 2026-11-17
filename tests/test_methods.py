"""Small-system checks independent of any archived result files."""

from math import comb

import numpy as np
import torch

from multi_rz.control import controlled_state, fidelity, optimize_phases
from multi_rz.effective import effective_generators, effective_state
from multi_rz.geometry import qfim, spectrum_statistics, state_jacobian
from multi_rz.model import apply_round, collision_sequence, dicke_state, excitation_basis, initial_state, occupations, round_matrix


def _full_hilbert_round(n, k, gamma_sh, gamma_in):
    """Independent 2^n reference calculation for tiny systems."""
    size = 2**n
    matrix = np.eye(size, dtype=np.complex128)
    for gamma, p, q in collision_sequence(n, k, gamma_sh, gamma_in):
        gate = np.zeros((size, size), dtype=np.complex128)
        for state in range(size):
            p_bit, q_bit = 1 << (n - p - 1), 1 << (n - q - 1)
            if bool(state & p_bit) == bool(state & q_bit):
                gate[state, state] = np.exp(1j * gamma)
            else:
                swapped = state ^ p_bit ^ q_bit
                gate[state, state] = np.cos(gamma)
                gate[swapped, state] = 1j * np.sin(gamma)
        matrix = gate @ matrix
    return matrix


def test_collision_matrix_matches_full_hilbert_space():
    n, k = 5, 2
    gamma_sh, gamma_in = 1.1, 0.6
    full = _full_hilbert_round(n, k, gamma_sh, gamma_in)
    basis = excitation_basis(n, k)
    indices = [sum(1 << (n - p - 1) for p in state) for state in basis]
    reduced = round_matrix(n, k, gamma_sh, gamma_in)
    np.testing.assert_allclose(reduced, full[np.ix_(indices, indices)], atol=1e-12)
    np.testing.assert_allclose(reduced.conj().T @ reduced, np.eye(comb(n, k)), atol=1e-12)
    np.testing.assert_allclose(apply_round(initial_state(n, k), n, k, gamma_sh, gamma_in), reduced @ initial_state(n, k))


def test_zero_control_and_common_phase_invariance():
    n, k, rounds = 5, 2, 3
    basis = excitation_basis(n, k)
    mask = torch.tensor(occupations(basis, n), dtype=torch.float64)
    matrix = torch.tensor(round_matrix(n, k, 1.2, 0.7))
    start = torch.tensor(initial_state(n, k))
    angles = torch.zeros((rounds, n), dtype=torch.float64)
    bare = controlled_state(matrix, mask, angles, start)
    direct = torch.linalg.matrix_power(matrix, rounds) @ start
    torch.testing.assert_close(bare, direct, atol=1e-12, rtol=0)
    shifted = controlled_state(matrix, mask, angles + 0.23, start)
    torch.testing.assert_close(fidelity(shifted, torch.tensor(dicke_state(n, k))), fidelity(bare, torch.tensor(dicke_state(n, k))))


def test_qfim_is_positive_semidefinite():
    n, k, rounds = 4, 2, 2
    matrix = torch.tensor(round_matrix(n, k, 1.2, 0.7))
    mask = torch.tensor(occupations(excitation_basis(n, k), n))
    start = torch.tensor(initial_state(n, k))
    angles = torch.linspace(-0.3, 0.3, rounds * (n - 1), dtype=torch.float64).reshape(rounds, n - 1)
    state, jac = state_jacobian(matrix, mask, start, angles)
    spectrum = qfim(state, jac)
    assert spectrum.shape == (rounds * (n - 1),) * 2
    assert torch.linalg.eigvalsh(spectrum).min().item() > -1e-9
    stats = spectrum_statistics(spectrum)
    assert 0 <= stats["effective_rank"] <= stats["numerical_rank"] + 1e-6


def test_optimizer_never_returns_worse_than_zero_angles():
    result = optimize_phases(4, 2, 2, 1.2, 0.7, restarts=2, epochs=3, seed=1, device="cpu")
    assert result.angles.shape == (2, 4)
    assert result.fidelity_after >= result.fidelity_before - 1e-12
    assert 0 <= result.fidelity_after <= 1 + 1e-12


def test_effective_generators_are_hermitian_and_propagation_unitary():
    model = effective_generators(4, 2)
    assert model.period >= 1
    np.testing.assert_allclose(model.shuttle, np.swapaxes(model.shuttle.conj(), -2, -1))
    np.testing.assert_allclose(model.internal, np.swapaxes(model.internal.conj(), -2, -1))
    angles = torch.zeros((2, model.period, model.n - 1), dtype=torch.float64)
    terminal = torch.zeros(model.n - 1, dtype=torch.float64)
    result = effective_state(model, 1.0, 0.1, angles, terminal)
    torch.testing.assert_close(result.norm(), torch.tensor(1.0, dtype=torch.float64), atol=1e-12, rtol=0)
