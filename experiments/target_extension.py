#!/usr/bin/env python
"""Phase C-run: optimize the appended target indices 8..15 for the 16/class bank.

This reuses the *exact* historical publication optimizer machinery
(`experiments/target_curves.py`) — batched Adam, last-zero
gauge, `optimize_horizon`, identical seed derivation and horizon cap — but takes
its target vectors from the append-only V4 bank instead of the old sequential
RNG generator. Only indices 8..15 are run; old indices 0..7 are reused from the
historical archive (Phase B reanalysis).

Protocol matches `pub-fullcurve-v1`:
  seed_banks=1, restarts=8, epochs=2000, lr=0.02, init_scale=0.25,
  float64/complex128, full integer horizon scan to kappa_cap=2.0,
  both coupling anchors (1.0,1.0) and (1.5,1.5), no threshold retirement.

The identical target vector is used at both couplings (paired identity), and the
optimizer budget/seed derivation is identical across couplings.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Reuse the historical optimizer verbatim for identical numerics.
sys.path.insert(0, str(ROOT / "experiments"))
import target_curves as pub  # noqa: E402

from src.control import make_c0, make_phase_mask  # noqa: E402
from src.physics import build_M  # noqa: E402

CLASSES = ("phase_uniform", "random_sign", "random_positive", "haar")
COUPLINGS = (("generic", 1.0, 1.0), ("nearcomm", 1.5, 1.5))
PROTOCOL_ID = "pub-fullcurve-v1"


def load_bank(bank_npz: Path, manifest: Path, lo: int, hi: int):
    man = json.loads(manifest.read_text())
    seeds = {(r["target_class"], int(r["target_index"])): r.get("v4_seed") for r in man["targets"]}
    data = np.load(bank_npz, allow_pickle=False)
    targets = []
    for cls in CLASSES:
        for idx in range(lo, hi):
            key = f"{cls}__{idx:02d}"
            vec = np.asarray(data[key], dtype=np.complex128)
            targets.append((cls, idx, vec, seeds[(cls, idx)]))
    return targets


def build_cells(targets, n: int, k: int, kappa_cap: float):
    c = math.comb(n, k)
    t_cap = max(1, math.ceil(kappa_cap * 2 * (c - 1) / (n - 1)))
    cells = []
    for coupling, gsh, gin in COUPLINGS:
        for cls, idx, vec, seed in targets:
            cells.append(
                {
                    "coupling": coupling,
                    "gamma_sh": gsh,
                    "gamma_in": gin,
                    "ray": "",
                    "vsh_unit": "",
                    "vin_unit": "",
                    "eps": "",
                    "target_class": cls,
                    "target_index": idx,
                    "target_seed": seed,
                    "target": vec,
                    "T_cap": t_cap,
                }
            )
    return cells, t_cap


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--bank-npz", type=Path, required=True)
    ap.add_argument("--bank-manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--append-lo", type=int, default=8)
    ap.add_argument("--append-hi", type=int, default=16)
    ap.add_argument("--kappa-cap", type=float, default=2.0)
    ap.add_argument("--seed-banks", type=int, default=1)
    ap.add_argument("--restarts", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--init-scale", type=float, default=0.25)
    ap.add_argument("--threshold", type=float, default=0.98)  # summary column only
    ap.add_argument("--plateau-tolerance", type=float, default=0.005)
    ap.add_argument("--plateau-window", type=int, default=3)
    ap.add_argument("--base-seed", type=int, default=9042026)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    ap.add_argument("--max-horizon", type=int, default=0, help="0 = full cap; else smoke cap")
    args = ap.parse_args()

    device = pub.choose_device(args.device)
    torch.set_default_dtype(torch.float64)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "checkpoints").mkdir(exist_ok=True)
    logger = pub.make_logger(args.out_dir)

    targets = load_bank(args.bank_npz, args.bank_manifest, args.append_lo, args.append_hi)
    cells, t_cap = build_cells(targets, args.N, args.K, args.kappa_cap)
    for cell in cells:
        cell["target_sha256"] = pub.vector_hash(cell["target"])

    # config (frozen provenance)
    cfg = {
        "created_at_utc": pub.utc_now(),
        "run_name": "phase_c_append_optimize",
        "protocol_id": PROTOCOL_ID,
        "study": "fig6_append",
        "N": args.N,
        "K": args.K,
        "C": math.comb(args.N, args.K),
        "append_indices": [args.append_lo, args.append_hi],
        "classes": list(CLASSES),
        "couplings": [list(c) for c in COUPLINGS],
        "kappa_cap": args.kappa_cap,
        "t_cap": t_cap,
        "seed_banks": args.seed_banks,
        "restarts": args.restarts,
        "epochs": args.epochs,
        "lr": args.lr,
        "init_scale": args.init_scale,
        "base_seed": args.base_seed,
        "device": str(device),
        "device_name": (torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"),
        "precision": "float64/complex128",
        "tf32": False,
        "bank_npz": str(args.bank_npz),
        "bank_manifest": str(args.bank_manifest),
        "n_cells": len(cells),
    }
    cfgp = args.out_dir / "config.json"
    if cfgp.exists():
        existing = json.loads(cfgp.read_text())
        for k in ("created_at_utc", "device_name"):
            existing.pop(k, None)
        cmp = dict(cfg)
        [cmp.pop(k, None) for k in ("created_at_utc", "device_name")]
        if existing != cmp:
            raise ValueError("existing config differs; choose a fresh output directory")
    else:
        pub.atomic_write_text(cfgp, json.dumps(cfg, indent=2, sort_keys=True) + "\n")

    curve_path = args.out_dir / "checkpoints" / "curves.csv"
    curve_rows = pub.load_csv(curve_path, pub.CURVE_FIELDS)
    done = {pub.row_key(r) for r in curve_rows}

    # Build matrices/mask/c0
    _, basis = build_M(args.N, args.K, 1.0, 1.0)
    matrix_cache = {}
    for coupling, gsh, gin in COUPLINGS:
        mnp, _ = build_M(args.N, args.K, gsh, gin)
        matrix_cache[(gsh, gin)] = torch.tensor(mnp, dtype=torch.complex128, device=device)
    mask_transpose = make_phase_mask(basis, args.N, device=device).to(torch.float64).transpose(0, 1).contiguous()
    c0 = make_c0(basis, args.K, device=device).to(torch.complex128)

    max_h = t_cap if args.max_horizon <= 0 else min(t_cap, args.max_horizon)
    logger.info("phase_c_append start D(%d,%d) cells=%d cap=%d device=%s", args.N, args.K, len(cells), max_h, device)

    class _A:  # adapter for pub.seed_for / pub.write_summary
        pass

    aa = _A()
    aa.base_seed = args.base_seed
    aa.study = "fig6_append"
    aa.protocol_id = PROTOCOL_ID
    aa.threshold = args.threshold
    aa.plateau_tolerance = args.plateau_tolerance
    aa.plateau_window = args.plateau_window

    for horizon in range(1, max_h + 1):
        active = [c for c in cells if int(c["T_cap"]) >= horizon]
        expected = {
            (
                "fig6_append",
                str(args.N),
                str(args.K),
                c["coupling"],
                "",
                "",
                c["target_class"],
                str(c["target_index"]),
                str(sb),
                str(r),
                str(horizon),
            )
            for c in active
            for sb in range(args.seed_banks)
            for r in range(args.restarts)
        }
        if expected.issubset(done):
            continue
        matrices = torch.stack([matrix_cache[(c["gamma_sh"], c["gamma_in"])] for c in active])
        tgt = torch.stack([torch.tensor(c["target"], dtype=torch.complex128, device=device) for c in active])
        seed = pub.seed_for(aa, args.N, args.K, horizon)
        fidelity = (
            pub.optimize_horizon(
                matrices=matrices,
                mask_transpose=mask_transpose,
                c0=c0,
                targets=tgt,
                horizon=horizon,
                n_qubits=args.N,
                seed_banks=args.seed_banks,
                restarts=args.restarts,
                epochs=args.epochs,
                learning_rate=args.lr,
                init_scale=args.init_scale,
                base_seed=seed,
            )
            .cpu()
            .numpy()
        )
        for ci, c in enumerate(active):
            for sb in range(args.seed_banks):
                for r in range(args.restarts):
                    row = {
                        "study": "fig6_append",
                        "protocol_id": PROTOCOL_ID,
                        "N": args.N,
                        "K": args.K,
                        "C": math.comb(args.N, args.K),
                        "coupling": c["coupling"],
                        "gamma_sh": c["gamma_sh"],
                        "gamma_in": c["gamma_in"],
                        "ray": "",
                        "vsh_unit": "",
                        "vin_unit": "",
                        "eps": "",
                        "target_class": c["target_class"],
                        "target_index": c["target_index"],
                        "target_seed": c["target_seed"],
                        "target_sha256": c["target_sha256"],
                        "seed_bank": sb,
                        "restart": r,
                        "optimizer_seed": seed,
                        "T_evaluated": horizon,
                        "T_cap": c["T_cap"],
                        "threshold": args.threshold,
                        "fidelity_observed_optimizer_dependent": float(fidelity[ci, sb, r]),
                        "epochs": args.epochs,
                        "completed_at_utc": pub.utc_now(),
                    }
                    key = pub.row_key({k: str(v) for k, v in row.items()})
                    if key not in done:
                        curve_rows.append(row)
                        done.add(key)
        pub.write_csv_atomic(curve_path, pub.CURVE_FIELDS, curve_rows)
        logger.info(
            "D(%d,%d) T=%d active=%d rows=%d Fmax=%.4f",
            args.N,
            args.K,
            horizon,
            len(active),
            len(curve_rows),
            float(fidelity.max()),
        )

    pub.write_summary(aa, curve_rows, args.out_dir)
    logger.info("phase_c_append complete D(%d,%d) rows=%d", args.N, args.K, len(curve_rows))
    print(f"done D({args.N},{args.K}) rows={len(curve_rows)} -> {curve_path}")


if __name__ == "__main__":
    main()
