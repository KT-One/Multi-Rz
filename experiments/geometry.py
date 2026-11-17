"""Geometry diagnostics for req-03_01.

Exact routines are intended for small and medium parameter counts. Matrix-free
QFIM products and stochastic traces are provided for larger runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

Tensor = torch.Tensor


@dataclass(frozen=True)
class SpectrumStats:
    hard_rank: int
    effective_rank: float
    trace: float
    trace2: float
    lambda_max: float
    lambda_min_nonzero: float
    condition: float
    threshold: float


def forward_state(
    M: Tensor,
    phase_mask: Tensor,
    theta_full: Tensor,
    c0: Tensor,
) -> Tensor:
    """Apply T controlled rounds using the tensor dtypes already supplied.

    Standard Rz(theta_j)=exp(-i theta_j Z/2) tensor-product convention; see
    src/control.py:forward_single. The parameterization differs from an
    earlier number-phase convention by theta_standard = -2 * theta_old."""
    c = c0
    complex_dtype = M.dtype
    for theta_t in theta_full:
        phase = (phase_mask @ theta_t) - 0.5 * theta_t.sum()
        c = torch.exp(1j * phase.to(complex_dtype)) * (M @ c)
    return c


def expand_parameters(theta_param: Tensor, n_qubits: int, mode: str) -> Tensor:
    """Map optimized parameters to a full (T,N) control tensor.

    raw:        theta_param already has N columns.
    last_zero:  optimize N-1 columns and fix the last qubit angle to zero.
    zero_mean:  optimize N-1 coordinates in the basis e_j-e_N, producing
                a per-layer zero-sum full vector.
    """
    if mode == "raw":
        if theta_param.shape[-1] != n_qubits:
            raise ValueError("raw mode requires N parameters per layer")
        return theta_param
    if theta_param.shape[-1] != n_qubits - 1:
        raise ValueError(f"{mode} mode requires N-1 parameters per layer")
    if mode == "last_zero":
        zero = torch.zeros(*theta_param.shape[:-1], 1, dtype=theta_param.dtype, device=theta_param.device)
        return torch.cat([theta_param, zero], dim=-1)
    if mode == "zero_mean":
        last = -theta_param.sum(dim=-1, keepdim=True)
        return torch.cat([theta_param, last], dim=-1)
    raise ValueError(f"unknown parameter mode: {mode}")


def state_from_flat(
    theta_flat: Tensor,
    *,
    T: int,
    n_qubits: int,
    mode: str,
    M: Tensor,
    phase_mask: Tensor,
    c0: Tensor,
) -> Tensor:
    width = n_qubits if mode == "raw" else n_qubits - 1
    theta_param = theta_flat.reshape(T, width)
    theta_full = expand_parameters(theta_param, n_qubits, mode)
    return forward_state(M, phase_mask, theta_full, c0)


def exact_state_jacobian(state_fn: Callable[[Tensor], Tensor], theta_flat: Tensor) -> tuple[Tensor, Tensor]:
    """Return state c and complex Jacobian Jc with shape (C,P)."""
    with torch.no_grad():
        c = state_fn(theta_flat).detach()

    def real_state(x: Tensor) -> Tensor:
        y = state_fn(x)
        return torch.cat([y.real, y.imag], dim=0)

    J = torch.autograd.functional.jacobian(real_state, theta_flat, vectorize=True)
    C = c.numel()
    Jc = J[:C] + 1j * J[C:]
    return c, Jc.to(c.dtype)


def direct_qfim(c: Tensor, Jc: Tensor) -> Tensor:
    """Pure-state QFIM in parameter space."""
    tangent_gram = Jc.conj().transpose(0, 1) @ Jc
    overlap = Jc.conj().transpose(0, 1) @ c
    Q = 4.0 * (tangent_gram - torch.outer(overlap, overlap.conj())).real
    return 0.5 * (Q + Q.transpose(0, 1))


def population_phase_qfim(c: Tensor, Jc: Tensor, probability_eps: float = 1e-14) -> dict[str, Tensor | int | float]:
    """Decompose the QFIM into population and relative-phase sectors.

    Rows with p <= probability_eps are excluded from the phase-coordinate
    expression because phase is undefined there. The caller should inspect
    ``masked_probabilities`` and ``decomposition_error``.
    """
    p = c.abs().square().real
    z = c.conj().unsqueeze(1) * Jc
    Jp = 2.0 * z.real
    valid = p > probability_eps

    P = Jc.shape[1]
    Fp = torch.zeros(P, P, dtype=Jp.dtype, device=Jp.device)
    Fphi = torch.zeros_like(Fp)
    if valid.any():
        pv = p[valid]
        Jpv = Jp[valid]
        Fp = Jpv.transpose(0, 1) @ (Jpv / pv.unsqueeze(1))

        Jphi = z.imag[valid] / pv.unsqueeze(1)
        mean_phase = pv @ Jphi
        Fphi = 4.0 * (Jphi.transpose(0, 1) @ (pv.unsqueeze(1) * Jphi) - torch.outer(mean_phase, mean_phase))

    Fp = 0.5 * (Fp + Fp.transpose(0, 1))
    Fphi = 0.5 * (Fphi + Fphi.transpose(0, 1))
    return {
        "F_population": Fp,
        "F_phase": Fphi,
        "probabilities": p,
        "masked_probabilities": int((~valid).sum().item()),
        "min_probability": float(p.min().item()),
    }


def spectrum_stats(matrix: Tensor, rel_tol: float = 1e-10, abs_tol: float = 1e-12) -> SpectrumStats:
    eig = torch.linalg.eigvalsh(0.5 * (matrix + matrix.transpose(0, 1))).real
    eig = eig.clamp_min(0.0)
    lam_max = float(eig.max().item()) if eig.numel() else 0.0
    threshold = max(abs_tol, rel_tol * lam_max)
    nz = eig[eig > threshold]
    hard_rank = int(nz.numel())
    trace = float(eig.sum().item())
    trace2 = float(eig.square().sum().item())
    effective = (trace * trace / trace2) if trace2 > 0 else 0.0
    lam_min = float(nz.min().item()) if hard_rank else 0.0
    condition = (lam_max / lam_min) if lam_min > 0 else float("inf")
    return SpectrumStats(
        hard_rank=hard_rank,
        effective_rank=effective,
        trace=trace,
        trace2=trace2,
        lambda_max=lam_max,
        lambda_min_nonzero=lam_min,
        condition=condition,
        threshold=threshold,
    )


def projective_control_rank(phase_mask: np.ndarray | Tensor, rel_tol: float = 1e-12) -> int:
    """Rank of Pi_perp P, the projectively independent per-layer controls."""
    if isinstance(phase_mask, torch.Tensor):
        x = phase_mask.detach().cpu().numpy()
    else:
        x = np.asarray(phase_mask)
    centered = x - x.mean(axis=0, keepdims=True)
    s = np.linalg.svd(centered, compute_uv=False)
    if s.size == 0:
        return 0
    return int(np.count_nonzero(s > rel_tol * s[0]))


def qfim_matvec(state_fn: Callable[[Tensor], Tensor], theta_flat: Tensor, vector: Tensor) -> Tensor:
    """Matrix-free product F_Q v for real parameters and a complex state."""
    theta = theta_flat.detach().requires_grad_(True)
    c, dc = torch.autograd.functional.jvp(state_fn, theta, vector, create_graph=False, strict=False)
    overlap = torch.vdot(c, dc)
    dc_perp = (dc - c * overlap).detach()
    scalar = 4.0 * torch.real(torch.vdot(dc_perp, state_fn(theta)))
    (grad,) = torch.autograd.grad(scalar, theta, retain_graph=False, create_graph=False)
    return grad.detach()


def hutchinson_qfim_traces(
    state_fn: Callable[[Tensor], Tensor],
    theta_flat: Tensor,
    probes: int = 16,
    seed: int = 0,
) -> dict[str, float]:
    """Estimate tr(F) and tr(F^2) with Rademacher probes."""
    if probes < 1:
        raise ValueError("probes must be positive")
    gen = torch.Generator(device=theta_flat.device).manual_seed(seed)
    tr_samples: list[float] = []
    tr2_samples: list[float] = []
    for _ in range(probes):
        z = torch.randint(0, 2, theta_flat.shape, generator=gen, device=theta_flat.device)
        z = z.to(theta_flat.dtype).mul_(2).sub_(1)
        Fz = qfim_matvec(state_fn, theta_flat, z)
        tr_samples.append(float(torch.dot(z, Fz).item()))
        tr2_samples.append(float(torch.dot(Fz, Fz).item()))
    trace = float(np.mean(tr_samples))
    trace2 = float(np.mean(tr2_samples))
    effective = trace * trace / trace2 if trace2 > 0 else 0.0
    return {
        "qfim_trace_est": trace,
        "qfim_trace2_est": trace2,
        "qfim_effective_rank_est": effective,
        "qfim_trace_stderr": float(np.std(tr_samples, ddof=1) / np.sqrt(probes)) if probes > 1 else 0.0,
        "qfim_trace2_stderr": float(np.std(tr2_samples, ddof=1) / np.sqrt(probes)) if probes > 1 else 0.0,
        "qfim_probes": probes,
    }


def lanczos_ritz(
    matvec: Callable[[Tensor], Tensor],
    dimension: int,
    *,
    steps: int = 32,
    seed: int = 0,
    device: torch.device,
    dtype: torch.dtype,
) -> np.ndarray:
    """Symmetric Lanczos with full reorthogonalization; returns Ritz values."""
    if dimension < 1:
        return np.empty(0)
    m = min(steps, dimension)
    gen = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn(dimension, generator=gen, device=device, dtype=dtype)
    q = q / q.norm().clamp_min(torch.finfo(dtype).eps)
    basis: list[Tensor] = []
    alphas: list[float] = []
    betas: list[float] = []
    beta_prev = 0.0
    q_prev = torch.zeros_like(q)

    for j in range(m):
        z = matvec(q)
        if j:
            z = z - beta_prev * q_prev
        alpha = torch.dot(q, z)
        z = z - alpha * q
        for old in basis:
            z = z - torch.dot(old, z) * old
        beta = z.norm()
        basis.append(q)
        alphas.append(float(alpha.item()))
        if j == m - 1 or float(beta.item()) <= 1e-14:
            break
        betas.append(float(beta.item()))
        q_prev, q = q, z / beta
        beta_prev = float(beta.item())

    k = len(alphas)
    tri = np.diag(alphas)
    if k > 1:
        off = np.asarray(betas[: k - 1])
        tri += np.diag(off, 1) + np.diag(off, -1)
    return np.linalg.eigvalsh(tri)
