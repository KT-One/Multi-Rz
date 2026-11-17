"""Exact collision dynamics in a fixed-excitation subspace."""

from itertools import combinations
from math import comb

import numpy as np


def excitation_basis(n: int, k: int) -> list[tuple[int, ...]]:
    """Computational basis with exactly k excited qubits, in lexicographic order."""
    if not (1 <= k < n):
        raise ValueError("require 1 <= k < n")
    return list(combinations(range(n), k))


def collision_sequence(n: int, k: int, gamma_sh: float, gamma_in: float):
    """Chronological partial-SWAP operations for one collision round.

    The first k qubits are initially excited. Remaining qubits form two
    registers, visited alternately by each of the first k qubits.
    """
    excitation_basis(n, k)
    split = (n - k) // 2
    left = range(k, k + split)
    right = range(k + split, n)
    sequence = []
    for ancilla in range(k):
        for position in range(max(len(left), len(right))):
            for register in (left, right):
                if position >= len(register):
                    continue
                site = register[position]
                sequence.append((gamma_sh, ancilla, site))
                if gamma_in != 0:
                    if position > 0:
                        sequence.append((gamma_in, site, register[position - 1]))
                    if position < len(register) - 1:
                        sequence.append((gamma_in, site, register[position + 1]))
    return tuple(sequence)


def occupations(basis: list[tuple[int, ...]], n: int) -> np.ndarray:
    """Binary excitation mask with shape (binomial(n,k), n)."""
    mask = np.zeros((len(basis), n), dtype=np.float64)
    for index, sites in enumerate(basis):
        mask[index, list(sites)] = 1
    return mask


def _swap_partner(basis: list[tuple[int, ...]], p: int, q: int) -> np.ndarray:
    positions = {sites: index for index, sites in enumerate(basis)}
    partner = []
    for sites in basis:
        changed = tuple(sorted(q if site == p else p if site == q else site for site in sites))
        partner.append(positions[changed])
    return np.asarray(partner, dtype=np.int64)


def apply_round(
    amplitudes: np.ndarray,
    n: int,
    k: int,
    gamma_sh: float,
    gamma_in: float,
) -> np.ndarray:
    """Propagate one round without forming a dense matrix.

    Axis 0 indexes the fixed-excitation basis; other axes are independent
    state vectors. Equal-occupation pairs gain exp(i gamma), while unequal
    pairs mix with cos(gamma) I + i sin(gamma) SWAP.
    """
    basis = excitation_basis(n, k)
    state = np.asarray(amplitudes, dtype=np.complex128).copy()
    if state.ndim < 1 or state.shape[0] != comb(n, k):
        raise ValueError("leading axis must match the excitation basis size")
    partners = {}
    for gamma, p, q in collision_sequence(n, k, gamma_sh, gamma_in):
        edge = tuple(sorted((p, q)))
        if edge not in partners:
            partners[edge] = _swap_partner(basis, p, q)
        partner = partners[edge]
        same = partner == np.arange(len(basis))
        shape = (len(basis),) + (1,) * (state.ndim - 1)
        state = np.where(
            same.reshape(shape),
            np.exp(1j * gamma) * state,
            np.cos(gamma) * state + 1j * np.sin(gamma) * state[partner],
        )
    return state


def round_matrix(n: int, k: int, gamma_sh: float, gamma_in: float) -> np.ndarray:
    """Exact dense one-round operator in the fixed-excitation basis."""
    return apply_round(np.eye(comb(n, k), dtype=np.complex128), n, k, gamma_sh, gamma_in)


def initial_state(n: int, k: int) -> np.ndarray:
    """Localized input with qubits 0,...,k-1 excited."""
    basis = excitation_basis(n, k)
    state = np.zeros(len(basis), dtype=np.complex128)
    state[basis.index(tuple(range(k)))] = 1
    return state


def dicke_state(n: int, k: int) -> np.ndarray:
    """Equal-amplitude, equal-phase Dicke target."""
    return np.full(comb(n, k), 1 / np.sqrt(comb(n, k)), dtype=np.complex128)
