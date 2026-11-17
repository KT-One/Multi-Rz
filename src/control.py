"""
control.py — Differentiable R_z control forward pass and Adam optimiser.

Torch only. No file I/O. No plotting.

Fidelity convention (canonical, used everywhere):
    F_raw = F_dicke = |Σ_s c_s|² / C
    This is the overlap with the canonical real Dicke state (1/√C)Σ|s⟩.
    It equals 1 iff all amplitudes are equal AND all phases are zero.
    The old magnitude-only metric (Σ|c_s|)²/C is available as f_abs_* but
    is NOT used in optimization or reporting.

GPU/CPU strategy
----------------
- All tensors placed on `device` (auto-detected: CUDA if available, else CPU).
- forward_single  : one (C,) state, one (T,N) theta  — used by optimize().
- forward_batch   : (C, B) state batch, (B, T, N) theta — all B γ points in one pass.
- optimize_batch  : runs all B γ points simultaneously, single Adam over (B, T, N) theta.
  On an A6000: B=6 costs the same GPU time as B=1 → 6× wall-clock speedup.

Public API:
    get_device()
    make_phase_mask(basis, N, device)       -> Tensor (C, N) float64
    make_c0(basis, K, device)              -> Tensor (C,)  complex128
    f_raw_single(c, C)                     -> Tensor scalar   [canonical F_dicke]
    f_raw_batch(c_batch, C)                -> Tensor (B,)     [canonical F_dicke]
    f_abs_single(c, C)                     -> Tensor scalar   [legacy magnitude-only]
    f_abs_batch(c_batch, C)                -> Tensor (B,)     [legacy magnitude-only]
    forward_single(M_t, pm, theta, c0)     -> Tensor (C,)
    forward_batch(M_stack, pm_stack, theta_batch, c0_stack) -> Tensor (C, B)
    optimize(N, K, T, gamma_sh, gamma_in, n_epochs, lr, device, patience) -> dict
    optimize_batch(N, K, T, gamma_grid, n_epochs, lr, device, patience)   -> list[dict]
"""

import torch
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import os

from .physics import build_M, initial_state_idx


def _optimize_worker(args):
    """Top-level function for ProcessPoolExecutor pickling.
    Accepts pre-built M_np and basis from parent to avoid redundant build_M calls.
    """
    N, K, T, gsh, gin, n_epochs, lr, M_np, basis, patience = args
    device = torch.device("cpu")
    C = len(basis)
    M_t = torch.tensor(M_np, dtype=torch.complex128, device=device)
    pm = make_phase_mask(basis, N, device=device)
    c0 = make_c0(basis, K, device=device)
    return _optimize_inner(N, K, T, gsh, gin, n_epochs, lr, device, M_t, pm, c0, C, patience=patience)


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------


def get_device():
    """Return CUDA device if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Tensor constructors
# ---------------------------------------------------------------------------


def make_phase_mask(basis, N, device=None):
    """
    phase_mask[s, j] = 1.0 if qubit j in basis[s], else 0.0.
    Shape (C, N), float64, on device.
    """
    if device is None:
        device = get_device()
    C = len(basis)
    mask = torch.zeros(C, N, dtype=torch.float64, device=device)
    for s, state in enumerate(basis):
        for j in state:
            mask[s, j] = 1.0
    return mask


def make_c0(basis, K, device=None):
    """Initial state: ancillas 0..K-1 excited. Shape (C,), complex128, on device."""
    if device is None:
        device = get_device()
    C = len(basis)
    c0 = torch.zeros(C, dtype=torch.complex128, device=device)
    c0[initial_state_idx(basis, K)] = 1.0
    return c0


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def f_raw_single(c, C):
    """F_raw = |Σc_s|² / C  for c: (C,) complex128.
    Canonical Dicke fidelity: overlap with (1/√C)Σ|s⟩.
    Equals 1 iff all amplitudes equal 1/√C AND all phases are zero."""
    return (c.sum().abs() ** 2) / C


def f_raw_batch(c_batch, C):
    """F_raw per gamma for c_batch: (C, B) complex128. Returns (B,)."""
    return (c_batch.sum(dim=0).abs() ** 2) / C


def f_abs_single(c, C):
    """Legacy magnitude-only metric: (Σ|c_s|)² / C  for c: (C,) complex128.
    Phase-blind — only checks equal-weight amplitudes. NOT used in optimization.
    Used in Vu et al. paper"""
    return (c.abs().sum() ** 2) / C


def f_abs_batch(c_batch, C):
    """Legacy magnitude-only metric per gamma. NOT used in optimization.
    Used in Vu et al. paper"""
    return (c_batch.abs().sum(dim=0) ** 2) / C


# ---------------------------------------------------------------------------
# Forward passes
# ---------------------------------------------------------------------------


def forward_single(M_t, phase_mask, theta, c0):
    """
    Single-gamma controlled forward pass.

    M_t        : (C, C) complex128 — fixed, no grad
    phase_mask : (C, N) float64   — fixed, no grad
    theta      : (T, N) float64   — learnable
    c0         : (C,)  complex128 — fixed, no grad

    Returns c(T): (C,) complex128

    Convention: each qubit j carries the standard single-qubit gate
    Rz(theta_j) = exp(-i theta_j Z/2) = diag(exp(-i theta_j/2), exp(+i theta_j/2)).
    Tensoring over N qubits and restricting to the K-excitation basis (phase_mask
    P_sj=1 iff qubit j is excited in basis state s) gives, per round,
        phi(s) = (P @ theta)_s - 0.5*sum(theta),
    i.e. phase_mask @ theta contributes +1 (not -1/2) per excited qubit, with the
    s-independent term -0.5*sum(theta) the exact (physically inert) global phase.
    An alternative number-phase convention is equivalent after the
    parameter redefinition theta_standard = -2 * theta_old.
    """
    c = c0.clone()
    for t in range(theta.shape[0]):
        phi = (phase_mask @ theta[t]) - 0.5 * theta[t].sum()
        rz_diag = torch.exp(1j * phi.to(torch.complex128))
        c = rz_diag * (M_t @ c)
    return c


def forward_batch(M_stack, phase_mask_stack, theta_batch, c0_stack):
    """
    Batched forward pass for B gamma points simultaneously.

    M_stack          : (B, C, C) complex128
    phase_mask_stack : (B, C, N) float64
    theta_batch      : (B, T, N) float64
    c0_stack         : (C, B)   complex128

    Returns c(T): (C, B) complex128

    Convention: standard Rz(theta_j)=exp(-i theta_j Z/2) tensor product (see
    forward_single docstring). Per round, per gamma:
        phi[b, t, s] = (P@theta)[b,t,s] - 0.5*sum_j theta_batch[b,t,j]
    All phi values are precomputed at once (no sequential dep across t):
        shape: bmm( (B,C,N), (B,N,T) ) -> (B,C,T) -> permute -> (B,T,C)
    Then the T-loop applies M_stack and rz_diag in sequence.
    """
    # Precompute all phases: (B, T, C)
    theta_sum = theta_batch.sum(dim=-1)  # (B, T)
    phi_all = torch.bmm(
        phase_mask_stack,  # (B, C, N)
        theta_batch.permute(0, 2, 1),  # (B, N, T)
    ).permute(0, 2, 1)  # -> (B, T, C)
    phi_all = phi_all - 0.5 * theta_sum.unsqueeze(-1)  # broadcast (B,T,1)

    c = c0_stack.clone()  # (C, B)
    T = theta_batch.shape[1]
    for t in range(T):
        # phi_all[:, t, :] is (B, C); transpose to (C, B)
        phi_t = phi_all[:, t, :].t()
        rz_diag = torch.exp(1j * phi_t.to(torch.complex128))  # (C, B)
        # batched matmul: (B,C,C) @ (B,C,1) -> (B,C,1) -> (C,B)
        Mc = torch.bmm(M_stack, c.t().unsqueeze(-1)).squeeze(-1).t()
        c = rz_diag * Mc
    return c


# ---------------------------------------------------------------------------
# Single-gamma optimiser
# ---------------------------------------------------------------------------


def _optimize_inner(N, K, T, gamma_sh, gamma_in, n_epochs, lr, device, M_t, pm, c0, C, patience=100):
    """Core optimization loop — takes pre-built tensors, no build_M call.

    Optimizes F_raw = |Σc_s|²/C — overlap with the uniform Dicke state D(N,K) = (1/√C)Σ|s⟩.
    Requires both equal amplitudes AND zero relative phases. Equals 1 iff |ψ(T)⟩ = D(N,K) exactly.
    patience : int. Stop if loss does not improve by more than 1e-7 for this
               many consecutive epochs.
    """
    with torch.no_grad():
        c_zero = forward_single(M_t, pm, torch.zeros(T, N, dtype=torch.float64, device=device), c0)
        F_raw_before = float(f_raw_single(c_zero, C).item())

    theta = torch.zeros(T, N, dtype=torch.float64, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([theta], lr=lr)
    losses = []

    no_improve_count = 0
    best_loss = float("inf")
    best_theta = theta.detach().clone()

    pbar = tqdm(range(n_epochs), desc=f"gamma=({gamma_sh:.2f},{gamma_in:.2f})", leave=True, dynamic_ncols=True)
    try:
        for epoch in pbar:
            optimizer.zero_grad()
            c_T = forward_single(M_t, pm, theta, c0)
            loss = 1.0 - f_raw_single(c_T, C)
            loss.backward()
            optimizer.step()
            lv = loss.item()
            losses.append(lv)
            pbar.set_postfix({"loss": f"{lv:.4f}", "F": f"{1 - lv:.4f}"})

            if lv < best_loss - 1e-7:
                best_loss = lv
                best_theta = theta.detach().clone()
                no_improve_count = 0
            else:
                no_improve_count += 1
                if no_improve_count >= patience:
                    print(
                        f"  Early stop at epoch {epoch + 1}: no improvement for {patience} epochs "
                        f"(best_loss={best_loss:.6f})",
                        flush=True,
                    )
                    break
    except KeyboardInterrupt:
        print(f"  Interrupted at epoch {epoch + 1}, returning best so far (F={1 - best_loss:.4f})", flush=True)

    with torch.no_grad():
        c_opt = forward_single(M_t, pm, best_theta, c0)
        F_raw_after = float(f_raw_single(c_opt, C).item())

    return {
        "gamma_sh": gamma_sh,
        "gamma_in": gamma_in,
        "N": N,
        "K": K,
        "T": T,
        "C": C,
        "F_raw_before": F_raw_before,
        "F_raw_after": F_raw_after,
        "delta_F_raw": F_raw_after - F_raw_before,
        "losses": losses,
        "theta_opt": best_theta.cpu().numpy(),
    }


def optimize(N, K, T, gamma_sh, gamma_in, n_epochs, lr=1e-2, device=None, patience=100):
    """
    Optimise theta in R^{TxN} via Adam to maximise F_raw = |Σc_s|²/C for one gamma point.

    patience : int. Early stop if no loss improvement for this many epochs.

    Returns
    -------
    dict: gamma_sh, gamma_in, N, K, T, C,
          F_raw_before, F_raw_after, delta_F_raw,
          losses (list[float]), theta_opt (ndarray T x N)
    """
    if device is None:
        device = get_device()
    M_np, basis = build_M(N, K, gamma_sh, gamma_in)
    C = len(basis)
    M_t = torch.tensor(M_np, dtype=torch.complex128, device=device)
    pm = make_phase_mask(basis, N, device=device)
    c0 = make_c0(basis, K, device=device)
    return _optimize_inner(N, K, T, gamma_sh, gamma_in, n_epochs, lr, device, M_t, pm, c0, C, patience=patience)


# ---------------------------------------------------------------------------
# Batched optimiser — all gamma points simultaneously
# ---------------------------------------------------------------------------


def optimize_batch(N, K, T, gamma_grid, n_epochs, lr=1e-2, device=None, patience=100):
    """
    Optimise all B = len(gamma_grid) gamma points in one Adam loop.

    GPU path  : single batched (B, T, N) theta, one Adam step per epoch.
                All B γ run in one bmm → ~B× wall-clock speedup on A6000.
    CPU path  : auto-detected; spawns B parallel ProcessPoolExecutor workers,
                each running optimize() independently → genuine B-way parallelism.

    Optimizes F_raw = |Σc_s|²/C (canonical Dicke fidelity) for all gamma points.
    patience  : int. Early stop if no loss improvement for this many epochs.

    Returns
    -------
    list of B dicts (same schema as optimize())
    """
    if device is None:
        device = get_device()

    # --- CPU path: build M once per γ in parent, pass to parallel workers via RAM ---
    if device.type == "cpu":
        B = len(gamma_grid)
        workers = min(B, os.cpu_count() or 1)
        print(f"  CPU mode: building {B} M matrices in parent...", flush=True)
        maps = [build_M(N, K, gsh, gin) for gsh, gin in gamma_grid]
        print(f"  Spawning {workers} parallel workers  N={N} K={K}", flush=True)
        args = [(N, K, T, gsh, gin, n_epochs, lr, m[0], m[1], patience) for (gsh, gin), m in zip(gamma_grid, maps)]
        with ProcessPoolExecutor(max_workers=workers) as exe:
            results = list(
                tqdm(
                    exe.map(_optimize_worker, args), total=B, desc=f"cpu-parallel B={B}", leave=True, dynamic_ncols=True
                )
            )
        return results

    B = len(gamma_grid)
    print(f"  Building {B} stroboscopic maps  N={N} K={K}...", flush=True)
    maps = [build_M(N, K, gsh, gin) for gsh, gin in gamma_grid]
    bases = [m[1] for m in maps]
    C = len(bases[0])

    M_stack = torch.stack([torch.tensor(m[0], dtype=torch.complex128, device=device) for m in maps])  # (B, C, C)

    pm_stack = torch.stack([make_phase_mask(b, N, device=device) for b in bases])  # (B, C, N)

    c0_stack = torch.stack([make_c0(b, K, device=device) for b in bases]).t()  # (C, B)

    # Uncontrolled baseline
    with torch.no_grad():
        c_zero = forward_batch(M_stack, pm_stack, torch.zeros(B, T, N, dtype=torch.float64, device=device), c0_stack)
        F_before = f_raw_batch(c_zero, C).cpu().tolist()

    theta = torch.zeros(B, T, N, dtype=torch.float64, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([theta], lr=lr)
    losses_b = [[] for _ in range(B)]

    no_improve_count = 0
    best_loss = float("inf")
    best_theta = theta.detach().clone()

    pbar = tqdm(range(n_epochs), desc=f"batch B={B} N={N} K={K}", leave=True, dynamic_ncols=True)
    try:
        for epoch in pbar:
            optimizer.zero_grad()
            c_T = forward_batch(M_stack, pm_stack, theta, c0_stack)  # (C, B)
            Fs = f_raw_batch(c_T, C)  # (B,) — canonical Dicke fidelity
            loss = (1.0 - Fs).mean()
            loss.backward()
            optimizer.step()

            lv = loss.item()
            Fs_np = Fs.detach().cpu().numpy()
            for b in range(B):
                losses_b[b].append(float(1.0 - Fs_np[b]))
            pbar.set_postfix({"loss": f"{lv:.4f}", "F_mean": f"{Fs_np.mean():.4f}", "F_min": f"{Fs_np.min():.4f}"})

            if lv < best_loss - 1e-7:
                best_loss = lv
                best_theta = theta.detach().clone()
                no_improve_count = 0
            else:
                no_improve_count += 1
                if no_improve_count >= patience:
                    print(
                        f"  Early stop at epoch {epoch + 1}: no improvement for {patience} epochs "
                        f"(best_loss={best_loss:.6f})",
                        flush=True,
                    )
                    break
    except KeyboardInterrupt:
        print(f"  Interrupted at epoch {epoch + 1}, returning best so far (F={1 - best_loss:.4f})", flush=True)

    with torch.no_grad():
        c_opt = forward_batch(M_stack, pm_stack, best_theta, c0_stack)
        F_after = f_raw_batch(c_opt, C).cpu().tolist()

    theta_np = best_theta.cpu().numpy()  # (B, T, N)

    results = []
    for b, (gsh, gin) in enumerate(gamma_grid):
        results.append(
            {
                "gamma_sh": gsh,
                "gamma_in": gin,
                "N": N,
                "K": K,
                "T": T,
                "C": C,
                "F_raw_before": F_before[b],
                "F_raw_after": F_after[b],
                "delta_F_raw": F_after[b] - F_before[b],
                "losses": losses_b[b],
                "theta_opt": theta_np[b],
            }
        )
        print(
            f"  gamma=({gsh:.2f},{gin:.2f})  "
            f"F_before={F_before[b]:.4f}  F_after={F_after[b]:.4f}  "
            f"dF={F_after[b] - F_before[b]:.4f}",
            flush=True,
        )
    return results
