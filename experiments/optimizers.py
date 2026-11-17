"""Optimization helpers for req-03_01.

The optimizer only provides lower bounds on F_max(T). Nothing in this module
certifies global optimality or controllability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

Tensor = torch.Tensor


@dataclass
class OptimizationResult:
    theta: Tensor
    fidelity: float
    loss: float
    restart: int
    epochs_run: int
    optimizer: str


def make_target(
    kind: str,
    dimension: int,
    *,
    seed: int,
    device: torch.device,
    complex_dtype: torch.dtype,
) -> Tensor:
    """Construct a normalized target in the fixed-excitation basis."""
    real_dtype = torch.float64 if complex_dtype == torch.complex128 else torch.float32
    gen = torch.Generator(device=device).manual_seed(seed)

    if kind == "dicke":
        target = torch.ones(dimension, dtype=complex_dtype, device=device)
    elif kind == "flat_random_phase":
        phase = 2.0 * torch.pi * torch.rand(dimension, generator=gen, dtype=real_dtype, device=device)
        target = torch.exp(1j * phase.to(complex_dtype))
    elif kind == "random_positive":
        target = (
            torch.rand(dimension, generator=gen, dtype=real_dtype, device=device)
            .clamp_min(torch.finfo(real_dtype).eps)
            .to(complex_dtype)
        )
    elif kind == "haar":
        real = torch.randn(dimension, generator=gen, dtype=real_dtype, device=device)
        imag = torch.randn(dimension, generator=gen, dtype=real_dtype, device=device)
        target = (real + 1j * imag).to(complex_dtype)
    else:
        raise ValueError(f"unknown target kind: {kind}")

    return target / target.norm()


def fidelity(state: Tensor, target: Tensor) -> Tensor:
    return torch.vdot(target, state).abs().square().real


def _initial_theta(
    parameter_count: int,
    *,
    restart: int,
    seed: int,
    scale: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    if restart == 0:
        return torch.zeros(parameter_count, dtype=dtype, device=device)
    gen = torch.Generator(device=device).manual_seed(seed + restart)
    return scale * torch.randn(parameter_count, generator=gen, dtype=dtype, device=device)


def optimize_multistart(
    state_fn: Callable[[Tensor], Tensor],
    target: Tensor,
    parameter_count: int,
    *,
    restarts: int = 3,
    epochs: int = 2000,
    lr: float = 2e-2,
    seed: int = 0,
    init_scale: float = 0.25,
    optimizer: str = "adam_lbfgs",
    lbfgs_steps: int = 100,
    fidelity_stop: float = 1.0 - 1e-12,
    patience: int = 300,
    improvement_tol: float = 1e-12,
) -> OptimizationResult:
    """Return the best observed solution over deterministic restarts.

    Restart zero uses all-zero controls. Later restarts use seeded Gaussian
    controls. ``adam_lbfgs`` runs Adam followed by an L-BFGS refinement.
    """
    if restarts < 1:
        raise ValueError("restarts must be positive")
    if optimizer not in {"adam", "lbfgs", "adam_lbfgs"}:
        raise ValueError(f"unknown optimizer: {optimizer}")

    real_dtype = torch.float64 if target.dtype == torch.complex128 else torch.float32
    best: OptimizationResult | None = None

    for restart in range(restarts):
        theta = _initial_theta(
            parameter_count,
            restart=restart,
            seed=seed,
            scale=init_scale,
            device=target.device,
            dtype=real_dtype,
        ).requires_grad_(True)
        epochs_run = 0

        def loss_fn() -> Tensor:
            return 1.0 - fidelity(state_fn(theta), target)

        if optimizer in {"adam", "adam_lbfgs"}:
            opt = torch.optim.Adam([theta], lr=lr)
            best_local = float("inf")
            stale = 0
            for epoch in range(epochs):
                opt.zero_grad(set_to_none=True)
                loss = loss_fn()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at restart={restart}, epoch={epoch}")
                loss.backward()
                opt.step()
                epochs_run = epoch + 1

                value = float(loss.detach().item())
                if value < best_local - improvement_tol:
                    best_local = value
                    stale = 0
                else:
                    stale += 1
                if 1.0 - value >= fidelity_stop or stale >= patience:
                    break

        if optimizer in {"lbfgs", "adam_lbfgs"} and lbfgs_steps > 0:
            opt2 = torch.optim.LBFGS(
                [theta],
                lr=1.0,
                max_iter=lbfgs_steps,
                tolerance_grad=1e-12,
                tolerance_change=1e-14,
                history_size=min(100, max(10, parameter_count)),
                line_search_fn="strong_wolfe",
            )

            def closure() -> Tensor:
                opt2.zero_grad(set_to_none=True)
                loss = loss_fn()
                loss.backward()
                return loss

            opt2.step(closure)

        with torch.no_grad():
            state = state_fn(theta)
            f_value = float(fidelity(state, target).item())
            loss_value = 1.0 - f_value
            candidate = OptimizationResult(
                theta=theta.detach().clone(),
                fidelity=f_value,
                loss=loss_value,
                restart=restart,
                epochs_run=epochs_run,
                optimizer=optimizer,
            )
        if best is None or candidate.fidelity > best.fidelity:
            best = candidate

    assert best is not None
    return best
