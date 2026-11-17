"""Exact matrix-free fixed-excitation propagation for one collision round.

The dense reference remains :func:`src.physics.build_M`.  This operator uses
the same chronological gate word but applies each partial-SWAP directly to a
state vector through its excitation-swap partner permutation.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch

from src.physics import chronological_gate_sequence

Tensor = torch.Tensor


@dataclass(frozen=True)
class _Gate:
    gamma: float
    partner: Tensor
    same: Tensor


class MatrixFreeRound:
    """Apply the exact chronological collision word without materializing ``M``.

    The final axis of every input is the fixed-excitation basis. Leading axes
    are preserved, allowing the same operator to be shared across batches.
    """

    def __init__(self, N: int, K: int, gamma_sh: float, gamma_in: float, *, device: torch.device):
        self.backend = "matrix_free"
        self.N = N
        self.K = K
        self.gamma_sh = gamma_sh
        self.gamma_in = gamma_in
        self.device = device
        self.basis = list(combinations(range(N), K))
        self.C = len(self.basis)
        index = {state: i for i, state in enumerate(self.basis)}
        partners: dict[tuple[int, int], Tensor] = {}

        for _, p, q in chronological_gate_sequence(N, K, gamma_sh, gamma_in):
            edge = (min(p, q), max(p, q))
            if edge in partners:
                continue
            partner = np.empty(self.C, dtype=np.int64)
            for state_index, state in enumerate(self.basis):
                occupied = set(state)
                if (p in occupied) == (q in occupied):
                    partner[state_index] = state_index
                    continue
                swapped = tuple(sorted((occupied - {p, q}) | ({q} if p in occupied else {p})))
                partner[state_index] = index[swapped]
            partners[edge] = torch.tensor(partner, dtype=torch.long, device=device)

        self._gates = tuple(
            _Gate(
                gamma,
                partners[(min(p, q), max(p, q))],
                partners[(min(p, q), max(p, q))] == torch.arange(self.C, device=device),
            )
            for gamma, p, q in chronological_gate_sequence(N, K, gamma_sh, gamma_in)
        )

    @staticmethod
    def _apply_gate(state: Tensor, gamma: float, partner: Tensor, same: Tensor) -> Tensor:
        cos_gamma = float(np.cos(gamma))
        sin_gamma = float(np.sin(gamma))
        mixed = cos_gamma * state + (1j * sin_gamma) * state.index_select(-1, partner)
        phase = complex(np.cos(gamma), np.sin(gamma))
        return torch.where(same, state * phase, mixed)

    def apply(self, state: Tensor) -> Tensor:
        """Apply one physical collision round in chronological order."""
        if state.shape[-1] != self.C:
            raise ValueError(f"expected final dimension {self.C}, got {state.shape[-1]}")
        result = state
        for gate in self._gates:
            result = self._apply_gate(result, gate.gamma, gate.partner, gate.same)
        return result

    def adjoint(self, state: Tensor) -> Tensor:
        """Apply the exact adjoint round, useful for deterministic checks."""
        if state.shape[-1] != self.C:
            raise ValueError(f"expected final dimension {self.C}, got {state.shape[-1]}")
        result = state
        for gate in reversed(self._gates):
            result = self._apply_gate(result, -gate.gamma, gate.partner, gate.same)
        return result

    def __call__(self, state: Tensor) -> Tensor:
        return self.apply(state)


class DenseRound:
    """Exact dense round wrapper that shares one canonical map across batches."""

    def __init__(self, matrix: Tensor, basis: list[tuple[int, ...]]):
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("matrix must be square")
        if matrix.shape[0] != len(basis):
            raise ValueError("matrix and basis dimensions disagree")
        self.backend = "dense"
        self.matrix = matrix
        self.basis = basis
        self.C = len(basis)

    def apply(self, state: Tensor) -> Tensor:
        if state.shape[-1] != self.C:
            raise ValueError(f"expected final dimension {self.C}, got {state.shape[-1]}")
        if state.ndim == 1:
            return self.matrix @ state
        return state @ self.matrix.transpose(0, 1)

    def adjoint(self, state: Tensor) -> Tensor:
        if state.shape[-1] != self.C:
            raise ValueError(f"expected final dimension {self.C}, got {state.shape[-1]}")
        if state.ndim == 1:
            return self.matrix.conj().transpose(0, 1) @ state
        return state @ self.matrix.conj()

    def __call__(self, state: Tensor) -> Tensor:
        return self.apply(state)
