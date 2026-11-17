"""Pure-state quantum Fisher information and spectrum statistics."""

import torch

from .control import controlled_state


def state_jacobian(
    matrix: torch.Tensor,
    mask: torch.Tensor,
    initial: torch.Tensor,
    angles: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return state (C,) and complex Jacobian (C, T*(n-1)).

    The last qubit angle is fixed to zero in every round to remove the
    unobservable common-angle direction. Use float64/complex128 throughout.
    """
    if angles.ndim != 2 or angles.shape[1] != mask.shape[1] - 1:
        raise ValueError("angles must have shape (rounds, n-1)")
    flat = angles.detach().clone().requires_grad_()

    def state_fn(parameters):
        full = torch.nn.functional.pad(parameters.reshape_as(angles), (0, 1))
        return controlled_state(matrix, mask, full, initial)

    with torch.no_grad():
        state = state_fn(flat)

    def real_fn(parameters):
        vector = state_fn(parameters)
        return torch.cat((vector.real, vector.imag))

    jac = torch.autograd.functional.jacobian(real_fn, flat, vectorize=True)
    jac = jac.reshape(state.numel() * 2, -1)
    complex_jac = jac[: state.numel()] + 1j * jac[state.numel() :]
    return state, complex_jac


def qfim(state: torch.Tensor, jacobian: torch.Tensor) -> torch.Tensor:
    """Q_ij = 4 Re(<d_i|d_j> - <d_i|psi><psi|d_j>)."""
    gram = jacobian.conj().T @ jacobian
    overlap = jacobian.conj().T @ state
    matrix = 4.0 * (gram - torch.outer(overlap, overlap.conj())).real
    return (matrix + matrix.T) / 2


def spectrum_statistics(matrix: torch.Tensor, relative_cutoff: float = 1e-9) -> dict[str, float | int]:
    """Numerical rank and effective rank, tr(Q)^2/tr(Q^2)."""
    eigenvalues = torch.linalg.eigvalsh((matrix + matrix.T) / 2).clamp_min(0)
    largest = float(eigenvalues.max().item()) if eigenvalues.numel() else 0.0
    threshold = relative_cutoff * largest
    trace = float(eigenvalues.sum().item())
    trace_squared = float(eigenvalues.square().sum().item())
    rank = int((eigenvalues > threshold).sum().item()) if largest > 0 else 0
    return {
        "numerical_rank": rank,
        "effective_rank": trace**2 / trace_squared if trace_squared else 0.0,
        "largest_eigenvalue": largest,
        "threshold": threshold,
    }
