#!/usr/bin/env python3
"""Phase E (effective): independently solve the effective value curve F_eff(tau).

The effective near-SWAP control model (B6/UFS) has generator

    K(theta) = (1/q) sum_r (H_sh[r] + lambda * H_in[r]) * phase(theta)

with lambda = delta_in/delta_sh the direction ratio and slow time tau = delta_sh * T.
This driver sweeps tau for each (sector, lambda), optimizes F_eff(tau) with the
frozen effective solver, and reports the value curve plus the hitting contour
tau_hit_eff(F).

CRITICAL: this solver is run WITHOUT any access to microscopic crossing times.
No theory coefficient is fitted here. The microscopic comparison is a separate
step (microscopic_curve.py + effective_comparison.py).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from effective_solver import ffast, optimize_case, resolve_device  # noqa: E402

FIDELITIES = [0.95, 0.98, 0.99, 0.999]


def p_for_tau(tau: float, dt_target: float, p_min: int, p_max: int) -> int:
    return int(min(p_max, max(p_min, math.ceil(tau / dt_target))))


def tau_hit(taus: np.ndarray, feff: np.ndarray, F: float):
    """First tau where the monotone envelope reaches F, linearly interpolated."""
    env = np.maximum.accumulate(feff)
    if env[-1] < F:
        return None
    j = int(np.argmax(env >= F))
    if j == 0:
        return float(taus[0])
    f0, f1 = env[j - 1], env[j]
    t0, t1 = taus[j - 1], taus[j]
    if f1 == f0:
        return float(t1)
    return float(t0 + (F - f0) * (t1 - t0) / (f1 - f0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--lam", type=float, required=True, help="direction ratio delta_in/delta_sh")
    ap.add_argument("--taus", type=str, required=True, help="comma-separated slow-time grid")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--seed-tag", type=int, default=0)
    ap.add_argument("--dt-target", type=float, default=0.0625)
    ap.add_argument("--p-min", type=int, default=16)
    ap.add_argument("--p-max", type=int, default=96)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    device = resolve_device(args.device)
    taus = [float(x) for x in args.taus.split(",") if x.strip()]
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    F_fast = ffast(args.N, args.K)

    rows = []
    for tau in taus:
        P = p_for_tau(tau, args.dt_target, args.p_min, args.p_max)
        row, _ = optimize_case(
            args.N, args.K, args.lam, tau, P, args.seeds, args.epochs, args.lr, args.seed_tag, device
        )
        rows.append(
            {
                "N": args.N,
                "K": args.K,
                "lam": args.lam,
                "tau": tau,
                "P": P,
                "F_eff": row["replay_fidelity"],
                "F_eff_best_opt": row["best_fidelity"],
                "all_best": row["all_best"],
                "seconds": row["seconds"],
                "device_name": row["device_name"],
                "F_fast": F_fast,
            }
        )
        print(
            f"D({args.N},{args.K}) lam={args.lam} tau={tau} P={P}: "
            f"F_eff={row['replay_fidelity']:.5f} ({row['seconds']:.1f}s)"
        )

    taus_arr = np.array([r["tau"] for r in rows])
    feff_arr = np.array([r["F_eff"] for r in rows])
    tau_hits = {str(F): tau_hit(taus_arr, feff_arr, F) for F in FIDELITIES}

    result = {
        "phase": "E-effective",
        "protocol": "V4-Q4-GPU-VAL-effcurve-v1",
        "N": args.N,
        "K": args.K,
        "lam": args.lam,
        "F_fast": F_fast,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "lr": args.lr,
        "seed_tag": args.seed_tag,
        "device": str(device),
        "note": "effective solver run without access to microscopic data; no coefficient fit",
        "curve": rows,
        "tau_hit_eff": tau_hits,
        "fidelities": FIDELITIES,
    }
    tag = f"D{args.N}K{args.K}_lam{args.lam}_seed{args.seed_tag}"
    (out_dir / f"eff_{tag}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"tau_hit_eff: {tau_hits}")
    print(f"wrote {out_dir / f'eff_{tag}.json'}")


if __name__ == "__main__":
    main()
