"""
probe.py — Grid sweep and single-query runners.

No file I/O. No matplotlib. Returns plain Python dicts/lists.
Caller is responsible for saving results and generating plots.

Public API:
    run_grid(N, K, T, gamma_grid, n_epochs, lr, batch, device, patience) -> list[dict]
    run_query(N, K, T, gamma_sh, gamma_in, n_epochs, lr, device, patience) -> dict
"""

from .control import optimize, optimize_batch, get_device


def run_grid(N, K, T, gamma_grid, n_epochs, lr=1e-2, batch=True, device=None, patience=100):
    """
    Optimise theta for each (gamma_sh, gamma_in) in gamma_grid.

    batch    : if True (default), run all gamma points simultaneously via
               optimize_batch — recommended for GPU, ~B× faster.
               If False, run sequentially via optimize — useful for debugging.
    patience : int. Early stop if no loss improvement for this many epochs.

    Returns
    -------
    list of dicts, one per gamma point.
    """
    if device is None:
        device = get_device()

    if batch:
        return optimize_batch(N, K, T, gamma_grid, n_epochs, lr=lr, device=device, patience=patience)

    results = []
    for gamma_sh, gamma_in in gamma_grid:
        print(f"\n  gamma=({gamma_sh:.2f},{gamma_in:.2f})", flush=True)
        r = optimize(N, K, T, gamma_sh, gamma_in, n_epochs, lr=lr, device=device, patience=patience)
        results.append(r)
        print(
            f"  F_raw_before={r['F_raw_before']:.4f}  F_raw_after={r['F_raw_after']:.4f}  dF={r['delta_F_raw']:.4f}",
            flush=True,
        )
    return results


def run_query(N, K, T, gamma_sh, gamma_in, n_epochs=3000, lr=1e-2, device=None, patience=100):
    """
    Single-query optimisation. Prints summary, returns result dict.

    patience : int. Early stop if no loss improvement for this many epochs.
    """
    if device is None:
        device = get_device()

    print(
        f"Query: N={N} K={K} T={T} gamma_sh={gamma_sh} gamma_in={gamma_in} epochs={n_epochs}  device={device}",
        flush=True,
    )
    r = optimize(N, K, T, gamma_sh, gamma_in, n_epochs, lr=lr, device=device, patience=patience)
    theta = r["theta_opt"]
    print(
        f"  F_raw_before = {r['F_raw_before']:.6f}\n"
        f"  F_raw_after  = {r['F_raw_after']:.6f}\n"
        f"  delta_F_raw  = {r['delta_F_raw']:.6f}\n"
        f"  theta_opt:   min={theta.min():.4f}  max={theta.max():.4f}"
        f"  std={theta.std():.4f}",
        flush=True,
    )
    return r
