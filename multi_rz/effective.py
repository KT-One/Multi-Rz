"""Near-SWAP effective generators derived from the collision permutation."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch

from .model import excitation_basis, initial_state, occupations


def _unperturbed_word(n: int, k: int):
    """Same collision order as the exact model, retaining every SWAP gate."""
    split = (n - k) // 2
    registers = (range(k, k + split), range(k + split, n))
    for ancilla in range(k):
        for position in range(max(map(len, registers))):
            for register in registers:
                if position >= len(register):
                    continue
                site = register[position]
                yield "sh", ancilla, site
                if position > 0:
                    yield "in", site, register[position - 1]
                if position < len(register) - 1:
                    yield "in", site, register[position + 1]


def _compose(p: tuple[int, ...], q: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(p[q[i]] for i in range(len(p)))


def _inverse(p: tuple[int, ...]) -> tuple[int, ...]:
    result = [0] * len(p)
    for i, value in enumerate(p):
        result[value] = i
    return tuple(result)


def _residue_edges(n: int, k: int):
    permutation = tuple(range(n))
    base = {"sh": Counter(), "in": Counter()}
    for family, a, b in _unperturbed_word(n, k):
        inverse = _inverse(permutation)
        base[family][tuple(sorted((inverse[a], inverse[b])))] += 1
        permutation = tuple(b if x == a else a if x == b else x for x in permutation)
    identity = tuple(range(n))
    period = 0
    current = identity
    while True:
        period += 1
        current = _compose(permutation, current)
        if current == identity:
            break
        if period > 10000:
            raise ValueError("permutation period exceeds supported limit")
    residues = []
    current = identity
    for _ in range(period):
        inverse = _inverse(current)
        family_edges = {}
        for family in ("sh", "in"):
            edges = Counter()
            for (a, b), multiplicity in base[family].items():
                edges[tuple(sorted((inverse[a], inverse[b])))] += multiplicity
            family_edges[family] = edges
        residues.append(family_edges)
        current = _compose(permutation, current)
    return residues


def _swap_matrix(basis: list[tuple[int, ...]], p: int, q: int) -> np.ndarray:
    position = {sites: i for i, sites in enumerate(basis)}
    matrix = np.zeros((len(basis), len(basis)), dtype=np.complex128)
    for i, sites in enumerate(basis):
        swapped = tuple(sorted(q if site == p else p if site == q else site for site in sites))
        matrix[position[swapped], i] = 1
    return matrix


@dataclass(frozen=True)
class EffectiveModel:
    occupations: np.ndarray    # (C, n)
    shuttle: np.ndarray        # (period, C, C)
    internal: np.ndarray       # (period, C, C)
    initial: np.ndarray        # (C,)
    n: int
    k: int

    @property
    def period(self) -> int:
        return self.shuttle.shape[0]


def effective_generators(n: int, k: int) -> EffectiveModel:
    """Residue-resolved Hermitian generators at the full-SWAP point.

    For gamma_sh=pi/2-epsilon and gamma_in=pi/2-lambda*epsilon,
    slow time is tau=epsilon*T. These are leading-order generators; their
    predictions are not exact at finite epsilon.
    """
    basis = excitation_basis(n, k)
    edges = _residue_edges(n, k)
    matrices = {(p, q): _swap_matrix(basis, p, q) for p in range(n) for q in range(p + 1, n)}

    def generator(family_edges, family):
        matrix = np.zeros((len(basis), len(basis)), dtype=np.complex128)
        for edge, count in family_edges[family].items():
            matrix += count * matrices[edge]
        return matrix

    return EffectiveModel(
        occupations=occupations(basis, n),
        shuttle=np.stack([generator(f, "sh") for f in edges]),
        internal=np.stack([generator(f, "in") for f in edges]),
        initial=initial_state(n, k),
        n=n,
        k=k,
    )


def effective_state(
    model: EffectiveModel,
    direction: float,
    slow_time: float,
    controls: torch.Tensor,
    terminal: torch.Tensor,
) -> torch.Tensor:
    """Evolve time slices with residue-dependent phase conjugations.

    controls: (slices, period, n-1); terminal: (n-1,). The first qubit
    phase is fixed to zero. All operations are differentiable.
    """
    if controls.ndim != 3 or controls.shape[1:] != (model.period, model.n - 1):
        raise ValueError("controls shape must be (slices, period, n-1)")
    if terminal.shape != (model.n - 1,):
        raise ValueError("terminal shape must be (n-1,)")
    device = controls.device
    occupancy = torch.as_tensor(model.occupations, dtype=torch.float64, device=device)
    generators = torch.as_tensor(model.shuttle + direction * model.internal, dtype=torch.complex128, device=device)
    state = torch.as_tensor(model.initial, dtype=torch.complex128, device=device)
    step = slow_time / controls.shape[0]
    for layer in controls:
        Hamiltonian = torch.zeros_like(generators[0])
        for generator, row in zip(generators.unbind(0), layer.unbind(0)):
            phase = occupancy @ torch.nn.functional.pad(row, (1, 0))
            Hamiltonian = Hamiltonian + generator * torch.exp(1j * (phase[None, :] - phase[:, None]))
        state = torch.matrix_exp(-1j * step * Hamiltonian / model.period) @ state
    phase = occupancy @ torch.nn.functional.pad(terminal, (1, 0))
    return state * torch.exp(1j * phase)


def optimize_effective(
    model: EffectiveModel,
    direction: float,
    slow_time: float,
    slices: int,
    *,
    epochs: int = 300,
    learning_rate: float = 0.05,
    seed: int = 0,
    device: str = "cpu",
) -> tuple[float, np.ndarray, np.ndarray]:
    """One Adam run for the leading-order effective Dicke fidelity."""
    if slices < 1 or epochs < 1:
        raise ValueError("slices and epochs must be positive")
    selected = torch.device(device)
    rng = torch.Generator(device=selected).manual_seed(seed)
    controls = ((2 * np.pi) * torch.rand(
        (slices, model.period, model.n - 1), device=selected, generator=rng, dtype=torch.float64
    ) - np.pi).requires_grad_()
    terminal = ((2 * np.pi) * torch.rand(
        (model.n - 1,), device=selected, generator=rng, dtype=torch.float64
    ) - np.pi).requires_grad_()
    optimizer = torch.optim.Adam([controls, terminal], lr=learning_rate)
    best = -1.0
    best_controls = None
    best_terminal = None
    for _ in range(epochs):
        optimizer.zero_grad()
        state = effective_state(model, direction, slow_time, controls, terminal)
        value = state.sum().abs().square() / state.numel()
        with torch.no_grad():
            if value.item() > best:
                best = float(value.item())
                best_controls = controls.detach().clone()
                best_terminal = terminal.detach().clone()
        (-value).backward()
        optimizer.step()
    with torch.no_grad():
        value = effective_state(model, direction, slow_time, controls, terminal).sum().abs().square() / len(model.initial)
        if value.item() > best:
            best = float(value.item())
            best_controls = controls.detach().clone()
            best_terminal = terminal.detach().clone()
    return best, best_controls.cpu().numpy(), best_terminal.cpu().numpy()
