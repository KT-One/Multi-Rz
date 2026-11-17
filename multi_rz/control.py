"""Differentiable per-round Rz gates and multistart fidelity optimization."""

from dataclasses import dataclass

import numpy as np
import torch

from .model import dicke_state, excitation_basis, initial_state, occupations, round_matrix


def choose_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    return device


def controlled_state(
    matrix: torch.Tensor,
    phase_mask: torch.Tensor,
    angles: torch.Tensor,
    initial: torch.Tensor,
) -> torch.Tensor:
    """Apply [Rz(angles[t]) M] in chronological order, t=0,...,T-1.

    Rz(theta) = diag(exp(-i theta/2), exp(i theta/2)). The fixed-excitation
    phase is phase_mask @ theta - sum(theta)/2. The final axis of angles is n.
    Leading batch axes of angles and initial are supported.
    """
    state = initial
    for angles_t in angles.unbind(dim=-2):
        state = torch.matmul(state, matrix.transpose(-1, -2))
        phase = torch.matmul(angles_t, phase_mask.transpose(0, 1))
        phase = phase - 0.5 * angles_t.sum(dim=-1, keepdim=True)
        state = state * torch.exp(1j * phase)
    return state


def fidelity(state: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Squared modulus of normalized state overlap, including relative phases."""
    return torch.abs((state * target.conj()).sum(dim=-1)).square().real


@dataclass
class OptimizationResult:
    fidelity_before: float
    fidelity_after: float
    angles: np.ndarray  # shape (rounds, n), in radians
    restart_fidelities: list[float]
    best_restart: int


def optimize_phases(
    n: int,
    k: int,
    rounds: int,
    gamma_sh: float,
    gamma_in: float,
    *,
    target: np.ndarray | None = None,
    restarts: int = 8,
    epochs: int = 500,
    learning_rate: float = 0.02,
    init_scale: float = 0.25,
    seed: int = 0,
    device: str = "auto",
) -> OptimizationResult:
    """Independent Adam restarts at a fixed integer round count.

    One restart begins at zero angles, the rest at Gaussian initial angles.
    The last qubit's angle is fixed to zero to remove a global-phase gauge.
    This returns the best *observed* fidelity, not a certified optimum.
    """
    if rounds < 1 or restarts < 1 or epochs < 1:
        raise ValueError("rounds, restarts and epochs must be positive")
    selected = choose_device(device)
    matrix = torch.as_tensor(round_matrix(n, k, gamma_sh, gamma_in), dtype=torch.complex128, device=selected)
    mask = torch.as_tensor(occupations(excitation_basis(n, k), n), dtype=torch.float64, device=selected)
    start = torch.as_tensor(initial_state(n, k), dtype=torch.complex128, device=selected)
    reference = dicke_state(n, k) if target is None else np.asarray(target, dtype=np.complex128)
    if reference.shape != (len(start),) or not np.isclose(np.linalg.norm(reference), 1.0):
        raise ValueError("target must be a normalized vector in the excitation basis")
    goal = torch.as_tensor(reference, dtype=torch.complex128, device=selected)
    baseline_angles = torch.zeros((rounds, n), dtype=torch.float64, device=selected)
    with torch.no_grad():
        baseline = fidelity(controlled_state(matrix, mask, baseline_angles, start), goal).item()

    rng = torch.Generator(device=selected).manual_seed(seed)
    parameters = torch.zeros((restarts, rounds, n - 1), dtype=torch.float64, device=selected)
    if restarts > 1:
        parameters[1:] = init_scale * torch.randn(
            (restarts - 1, rounds, n - 1), generator=rng, dtype=torch.float64, device=selected
        )
    parameters.requires_grad_()
    optimizer = torch.optim.Adam([parameters], lr=learning_rate)
    best_fidelities = torch.zeros(restarts, dtype=torch.float64, device=selected)
    best_parameters = parameters.detach().clone()
    for _ in range(epochs):
        optimizer.zero_grad()
        full_angles = torch.nn.functional.pad(parameters, (0, 1))
        states = controlled_state(matrix, mask, full_angles, start.expand(restarts, -1))
        values = fidelity(states, goal)
        with torch.no_grad():
            improved = values.detach() > best_fidelities
            best_fidelities = torch.where(improved, values.detach(), best_fidelities)
            best_parameters[improved] = parameters.detach()[improved]
        (-values.sum()).backward()
        optimizer.step()

    # Include the final Adam state as a candidate as well.
    with torch.no_grad():
        states = controlled_state(matrix, mask, torch.nn.functional.pad(parameters, (0, 1)), start.expand(restarts, -1))
        values = fidelity(states, goal)
        improved = values > best_fidelities
        best_fidelities = torch.where(improved, values, best_fidelities)
        best_parameters[improved] = parameters[improved]
        choice = int(best_fidelities.argmax().item())
        angles = torch.nn.functional.pad(best_parameters[choice], (0, 1))
        final = fidelity(controlled_state(matrix, mask, angles, start), goal).item()
    return OptimizationResult(
        fidelity_before=float(baseline),
        fidelity_after=float(final),
        angles=angles.cpu().numpy(),
        restart_fidelities=best_fidelities.cpu().tolist(),
        best_restart=choice,
    )
