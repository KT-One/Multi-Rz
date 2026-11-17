"""Numerical methods for multi-round Rz control of Dicke-state preparation."""

from .control import controlled_state, fidelity, optimize_phases
from .effective import effective_generators, effective_state, optimize_effective
from .geometry import qfim, spectrum_statistics, state_jacobian
from .model import apply_round, collision_sequence, dicke_state, excitation_basis, initial_state, round_matrix

__all__ = [
    "apply_round", "collision_sequence", "controlled_state", "dicke_state",
    "effective_generators", "effective_state", "excitation_basis", "fidelity",
    "initial_state", "optimize_effective", "optimize_phases", "qfim",
    "round_matrix", "spectrum_statistics", "state_jacobian",
]
