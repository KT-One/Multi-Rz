"""Target metrics and serialization helpers for req-03_01."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any

import numpy as np
import torch

Tensor = torch.Tensor


def fidelity(state: Tensor, target: Tensor) -> Tensor:
    return torch.vdot(target, state).abs().square().real


def amplitude_upper_bound(state: Tensor, target: Tensor) -> Tensor:
    """Maximum fidelity after independently aligning all basis-state phases."""
    return torch.sum(state.abs() * target.abs()).square().real


def conditional_phase_factor(state: Tensor, target: Tensor, eps: float = 1e-15) -> Tensor:
    upper = amplitude_upper_bound(state, target)
    return fidelity(state, target) / upper.clamp_min(eps)


def dicke_population_fidelity(state: Tensor) -> Tensor:
    C = state.numel()
    return state.abs().sum().square().real / C


def scalarize(value: Any) -> Any:
    if is_dataclass(value):
        return {k: scalarize(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {str(k): scalarize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scalarize(v) for v in value]
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def flatten(prefix: str, values: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in values.items():
        name = f"{prefix}_{key}" if prefix else key
        if isinstance(value, dict):
            out.update(flatten(name, value))
        else:
            out[name] = scalarize(value)
    return out
