#!/usr/bin/env python3
"""Phase E (microscopic, BATCHED): GPU-efficient finite-epsilon validation.

Batches all (lambda, eps) cells that
share a horizon T into a single optimizer call per sector, so the tiny
Hilbert-space maps fill the GPU better. Reproducibility is protected by giving
EACH cell its own deterministic seed derived from (N,K,lambda,eps,T): because
`batched_fidelities` is per-cell independent and Adam updates each parameter
from its own gradient/moments, every cell's result is bit-identical regardless
of how cells are grouped into batches.

Output records include per-cell deterministic seeds and match the
schema consumed by effective_comparison.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import target_curves as pub  # noqa: E402

from src.control import make_c0, make_phase_mask  # noqa: E402
from src.physics import build_M  # noqa: E402

FIDELITIES = [0.95, 0.98, 0.99, 0.999]
PI2 = math.pi / 2.0


def cell_seed(N, K, lam, eps, T, base_seed):
    key = f"micro-v2|N={N}|K={K}|lam={lam}|eps={eps}|T={T}|base={base_seed}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:7], "big")


def horizon_window(tau_hits, eps, window, t_max):
    hs = set()
    centers = {}
    for F, tau in tau_hits.items():
        if tau is None:
            continue
        c = int(round(tau / eps))
        centers[F] = c
        for off in range(-window, window + 1):
            t = c + off
            if 1 <= t <= t_max:
                hs.add(t)
    return hs, centers


def optimize_batch(matrices, mask_transpose, c0, targets, horizon, seeds, restarts, epochs, lr, init_scale, device):
    """Per-cell seeded batched Adam; returns best fidelity [cells, restarts]."""
    cells = matrices.shape[0]
    n_qubits = mask_transpose.shape[0]
    theta = torch.zeros(cells, 1, restarts, horizon, n_qubits - 1, dtype=torch.float64, device=device)
    for ci, sd in enumerate(seeds):
        g = torch.Generator(device=device).manual_seed(int(sd) % (2**63 - 1))
        block = init_scale * torch.randn(
            restarts, horizon, n_qubits - 1, generator=g, dtype=torch.float64, device=device
        )
        block[0] = 0.0  # restart 0 = zero init (matches frozen protocol)
        theta[ci, 0] = block
    theta.requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=lr)
    best = pub.batched_fidelities(theta, matrices, mask_transpose, c0, targets).detach()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        fid = pub.batched_fidelities(theta, matrices, mask_transpose, c0, targets)
        if not torch.isfinite(fid).all():
            raise FloatingPointError("non-finite fidelity")
        (1.0 - fid).sum().backward()
        opt.step()
        with torch.no_grad():
            best = torch.maximum(best, fid)
    return best.detach()[:, 0, :]  # [cells, restarts]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--lams", type=str, required=True, help="comma list")
    ap.add_argument("--epsilons", type=str, required=True, help="comma list")
    ap.add_argument("--eff-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--restarts", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--init-scale", type=float, default=0.25)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--t-max", type=int, default=400)
    ap.add_argument("--base-seed", type=int, default=9042026)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    device = pub.choose_device(args.device if args.device in ("auto", "cpu", "cuda") else "cuda")
    torch.set_default_dtype(torch.float64)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    N, K = args.N, args.K
    C = math.comb(N, K)
    lams = [float(x) for x in args.lams.split(",") if x.strip()]
    epss = [float(x) for x in args.epsilons.split(",") if x.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # sector-shared operators
    _, basis = build_M(N, K, 1.0, 1.0)
    mask_transpose = make_phase_mask(basis, N, device=device).to(torch.float64).transpose(0, 1).contiguous()
    c0 = make_c0(basis, K, device=device).to(torch.complex128)
    dicke = torch.full((C,), 1.0 / math.sqrt(C), dtype=torch.complex128, device=device)

    # per (lambda,eps): map + tau_hit + horizon window
    cells = {}  # (lam,eps) -> dict(M, tau_hit, window set, centers)
    for lam in lams:
        eff = json.loads((args.eff_dir / f"eff_D{N}K{K}_lam{lam}_seed0.json").read_text())
        tau_hit = eff["tau_hit_eff"]
        for eps in epss:
            gsh, gin = PI2 - eps, PI2 - lam * eps
            mnp, _ = build_M(N, K, gsh, gin)
            M = torch.tensor(mnp, dtype=torch.complex128, device=device)
            hs, centers = horizon_window(tau_hit, eps, args.window, args.t_max)
            cells[(lam, eps)] = {
                "M": M,
                "tau_hit": tau_hit,
                "gsh": gsh,
                "gin": gin,
                "window": hs,
                "centers": centers,
                "F": {},
            }

    # group by horizon T across all cells; run one batched optimize per T
    all_T = sorted({t for c in cells.values() for t in c["window"]})
    print(f"D({N},{K}) batched microscopic: {len(cells)} cells, {len(all_T)} distinct horizons")
    for T in all_T:
        active = [(key, c) for key, c in cells.items() if T in c["window"]]
        mats = torch.stack([c["M"] for _, c in active])
        tgts = dicke.unsqueeze(0).expand(len(active), C).contiguous()
        seeds = [cell_seed(N, K, key[0], key[1], T, args.base_seed) for key, _ in active]
        best = (
            optimize_batch(
                mats, mask_transpose, c0, tgts, T, seeds, args.restarts, args.epochs, args.lr, args.init_scale, device
            )
            .cpu()
            .numpy()
        )
        for i, (key, c) in enumerate(active):
            c["F"][T] = float(best[i].max())
        print(f"  T={T}: {len(active)} cells, Fmax={float(best.max()):.5f}")

    # write one micro JSON per (lambda,eps) with the v1 schema
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    for (lam, eps), c in cells.items():
        curve = [{"T_micro": T, "F_micro": c["F"][T], "eps_times_T": eps * T} for T in sorted(c["F"])]
        ts = np.array([r["T_micro"] for r in curve])
        fs = np.array([r["F_micro"] for r in curve])
        env = np.maximum.accumulate(fs) if len(fs) else fs
        eps_T_hit = {}
        for F in FIDELITIES:
            if len(fs) == 0 or env[-1] < F:
                eps_T_hit[str(F)] = None
            else:
                j = int(np.argmax(env >= F))
                eps_T_hit[str(F)] = float(eps * ts[j])
        skipped = {
            F: int(round(t / eps))
            for F, t in c["tau_hit"].items()
            if t is not None and int(round(t / eps)) > args.t_max
        }
        result = {
            "phase": "E-microscopic",
            "protocol": "V4-Q4-GPU-VAL-micro-v2-batched",
            "N": N,
            "K": K,
            "lam": lam,
            "eps": eps,
            "gamma_sh": c["gsh"],
            "gamma_in": c["gin"],
            "C": C,
            "device": str(device),
            "device_name": dev_name,
            "tau_hit_eff": c["tau_hit"],
            "contour_centers_T": c["centers"],
            "skipped_contours_over_tmax": skipped,
            "restarts": args.restarts,
            "epochs": args.epochs,
            "lr": args.lr,
            "per_cell_seed": True,
            "curve": curve,
            "eps_times_T_hit_micro": eps_T_hit,
            "fidelities": FIDELITIES,
        }
        (args.out_dir / f"micro_D{N}K{K}_lam{lam}_eps{eps}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"  wrote micro_D{N}K{K}_lam{lam}_eps{eps}.json  eps*T_hit={eps_T_hit}")


if __name__ == "__main__":
    main()
