"""
physics.py — Stroboscopic map and Dicke basis utilities.

Pure numpy. No ML, no torch, no file I/O.

Public API:
    build_M(N, K, gamma_sh, gamma_in, workers=None)
        -> (M: ndarray (C,C) complex128, basis: list of K-tuples)
    chronological_gate_sequence(N, K, gamma_sh, gamma_in)
        -> ordered partial-SWAP gates for one physical round
    initial_state_idx(basis, K) -> int

build_M works entirely in the C(N,K)-dimensional Dicke subspace — never
allocating 2^N state vectors. Each 2-qubit partial-SWAP on qubits (p,q)
acts on the Dicke subspace as a sparse matrix with 1×1 blocks (when both
or neither of p,q are excited) and 2×2 blocks (when exactly one is excited,
mixing the two states related by swapping the excitation between p and q).
M is the ordered product of all such sparse matrices following the exact
gate sequence of the physical collision round.

_pswap_subspace is fully vectorized (no Python loop over C basis states):
uses a boolean occupancy array (C,N) and numpy index scatter to build G.
"""

import numpy as np
from itertools import combinations
import os
from tqdm import tqdm

# Cache directory: <repo_root>/cache/build_M/
_CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "cache", "build_M")


def _cache_path(N, K, gamma_sh, gamma_in):
    return os.path.join(_CACHE_DIR, f"M_N{N}_K{K}_sh{gamma_sh:.6f}_in{gamma_in:.6f}.npz")


def _load_cache(path):
    d = np.load(path, allow_pickle=True)
    M = d["M"]
    basis = [tuple(t) for t in d["basis"]]
    return M, basis


def _save_cache(path, M, basis):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, M=M, basis=np.array(basis, dtype=np.int32))


def _basis_to_idx(bits, N):
    """Big-endian bitstring index: qubit 0 = MSB."""
    idx = 0
    for b in bits:
        idx |= 1 << (N - 1 - b)
    return idx


# ---------------------------------------------------------------------------
# Dicke-subspace partial-SWAP applied in-place to M (no dense G matrix)
# ---------------------------------------------------------------------------


def _apply_pswap_inplace(M, gamma, p, q, basis_set, basis_arr):
    """
    Apply partial_swap(gamma) on qubits (p,q) to M in-place: M <- G(p,q,gamma) @ M.

    Avoids constructing the C×C dense G matrix entirely.
    Instead, directly updates only the rows of M that are affected:

      both_same rows (p,q both excited or both unexcited):
          M[s, :] *= e^{iγ}           — scalar multiply, O(C) per row

      mix rows (exactly one of p,q excited), come in pairs (s, t=swap(s)):
          new_s = cos_g * M[s,:] + i*sin_g * M[t,:]
          new_t = cos_g * M[t,:] + i*sin_g * M[s,:]

    Total cost: O(C²) per gate instead of O(C³) for dense G @ M.
    """
    cos_g = np.cos(gamma)
    sin_g = np.sin(gamma)
    phase = cos_g + 1j * sin_g  # e^{iγ}

    p_in = basis_arr[:, p]  # (C,) bool
    q_in = basis_arr[:, q]  # (C,) bool

    both_same = p_in == q_in
    mix = ~both_same

    # both_same rows: scale by e^{iγ}
    M[both_same, :] *= phase

    # mix rows: paired 2×2 rotation
    mix_indices = np.where(mix)[0]
    if mix_indices.size == 0:
        return

    # Build partner array: partner[s_idx] = t_idx where t = swap(s) for p↔q
    # Process each pair once.
    visited = np.zeros(M.shape[0], dtype=bool)
    for s_idx in mix_indices:
        if visited[s_idx]:
            continue
        s_bits = list(np.where(basis_arr[s_idx])[0])
        s_bits_swap = [q if b == p else (p if b == q else b) for b in s_bits]
        t_idx = basis_set[tuple(sorted(s_bits_swap))]
        # In-place 2×2 update
        row_s = M[s_idx, :].copy()
        row_t = M[t_idx, :].copy()
        M[s_idx, :] = cos_g * row_s + (1j * sin_g) * row_t
        M[t_idx, :] = cos_g * row_t + (1j * sin_g) * row_s
        visited[s_idx] = True
        visited[t_idx] = True


def chronological_gate_sequence(N, K, gamma_sh, gamma_in):
    """Return the exact ordered partial-SWAP word for one collision round.

    This is shared by the canonical dense-map constructor and matrix-free
    propagators so they cannot silently drift to different collision orders.
    """
    A_pos = list(range(K))
    r_size = (N - K) // 2
    s_size = (N - K) - r_size
    r_reg = list(range(K, K + r_size))
    s_reg = list(range(K + r_size, N))
    max_reg = max(r_size, s_size)
    gate_seq = []
    for A in A_pos:
        for idx in range(max_reg):
            if idx < r_size:
                gate_seq.append((gamma_sh, A, r_reg[idx]))
                if gamma_in != 0:
                    if idx > 0:
                        gate_seq.append((gamma_in, r_reg[idx], r_reg[idx - 1]))
                    if idx < r_size - 1:
                        gate_seq.append((gamma_in, r_reg[idx], r_reg[idx + 1]))
            if idx < s_size:
                gate_seq.append((gamma_sh, A, s_reg[idx]))
                if gamma_in != 0:
                    if idx > 0:
                        gate_seq.append((gamma_in, s_reg[idx], s_reg[idx - 1]))
                    if idx < s_size - 1:
                        gate_seq.append((gamma_in, s_reg[idx], s_reg[idx + 1]))
    return tuple(gate_seq)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_M(N, K, gamma_sh, gamma_in, workers=None):
    """
    Build the C(N,K) × C(N,K) stroboscopic map M exactly.

    Operates entirely in the Dicke subspace (no 2^N allocations).
    Gate sequence follows the sequential physical collision scheme:
      For each ancilla A in A_pos (= 0..K-1):
        For each reg_collide_idx in 0..max_reg_size-1:
          (i)   partial_swap(gamma_sh) on (A, r_reg[idx])   if idx < r_size
          (ii)  intra-register collisions on r_reg           if gamma_in != 0
          (iii) partial_swap(gamma_sh) on (A, s_reg[idx])   if idx < s_size
          (iv)  intra-register collisions on s_reg           if gamma_in != 0

    Parameters
    ----------
    N, K       : system size and excitation number
    gamma_sh   : shuttle partial-swap angle
    gamma_in   : intra-register partial-swap angle
    workers    : unused (kept for API compatibility)

    Returns
    -------
    M     : ndarray, shape (C, C), dtype complex128
    basis : list of K-tuples, length C
    """
    cpath = _cache_path(N, K, gamma_sh, gamma_in)
    if os.path.exists(cpath):
        print(f"build_M: loading cache {os.path.basename(cpath)}", flush=True)
        return _load_cache(cpath)

    basis = list(combinations(range(N), K))
    C = len(basis)
    basis_set = {s: i for i, s in enumerate(basis)}  # tuple -> int, O(1) lookup

    # Precompute boolean occupancy array (C, N) — used by every _pswap_subspace call
    basis_arr = np.zeros((C, N), dtype=bool)
    for s_idx, s in enumerate(basis):
        for j in s:
            basis_arr[s_idx, j] = True

    gate_seq = chronological_gate_sequence(N, K, gamma_sh, gamma_in)

    # Build M by applying each gate in-place — O(C²) per gate, no dense G matrix
    M = np.eye(C, dtype=np.complex128)
    pbar = tqdm(gate_seq, desc=f"build_M N={N} K={K} C={C}", leave=False, dynamic_ncols=True)
    for gamma, p, q in pbar:
        _apply_pswap_inplace(M, gamma, p, q, basis_set, basis_arr)

    _save_cache(cpath, M, basis)
    print(f"build_M: saved cache {os.path.basename(cpath)}", flush=True)
    return M, basis


def initial_state_idx(basis, K):
    """Index in basis of the initial state: ancillas 0..K-1 excited."""
    return basis.index(tuple(range(K)))
