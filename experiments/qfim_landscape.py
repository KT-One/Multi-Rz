#!/usr/bin/env python
"""Exact-QFIM phase-bank landscape for the reproducible replacement of Fig. 2.

The driver evaluates the D(10,5) landscape at the structural horizon T=56
under the current last-zero physical phase gauge.  Four pre-drawn control
vectors are persisted before any coupling evaluation.  Sample 0 is the
predeclared main-figure reference; all four samples and pointwise robustness
statistics are retained for the Appendix and output archive.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.geometry import direct_qfim, exact_state_jacobian, spectrum_stats, state_from_flat  # noqa: E402
from src.control import make_c0, make_phase_mask  # noqa: E402
from src.physics import build_M  # noqa: E402

RUN_NAME = "fig2_phase_bank_qfim"
SAMPLE_FIELDS = [
    "N",
    "K",
    "C",
    "T",
    "parameterization",
    "grid_index_sh",
    "grid_index_in",
    "gamma_sh",
    "gamma_in",
    "sample_id",
    "phase_seed",
    "phase_sha256",
    "hard_rank",
    "PR",
    "cv2",
    "chi_F",
    "completed_at_utc",
]
REFERENCE_FIELDS = ["gamma_sh", "gamma_in", "PR", "sample_id", "phase_seed", "phase_sha256"]
ROBUSTNESS_FIELDS = [
    "gamma_sh",
    "gamma_in",
    "PR_mean",
    "PR_median",
    "PR_min",
    "PR_max",
    "PR_iqr",
    "samples",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_write(path: Path, text: str) -> None:
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def write_csv_atomic(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def load_csv(path: Path, fields: list[str]) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != fields:
            raise ValueError(f"unexpected CSV schema in {path}")
        return list(reader)


def vector_hash(vector: torch.Tensor) -> str:
    array = np.ascontiguousarray(vector.detach().cpu().numpy(), dtype=np.float64)
    return hashlib.sha256(array.tobytes()).hexdigest()


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(requested)


def make_logger(out_dir: Path) -> logging.Logger:
    logger = logging.getLogger(f"{RUN_NAME}.{out_dir.resolve()}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.FileHandler(out_dir / f"{RUN_NAME}.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)sZ %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%S"))
        logger.addHandler(handler)
    return logger


def create_phase_bank(
    samples: int, parameter_count: int, base_seed: int, device: torch.device
) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    bank: list[torch.Tensor] = []
    manifest: list[dict[str, Any]] = []
    for sample_id in range(samples):
        seed = base_seed + sample_id
        generator = torch.Generator(device=device).manual_seed(seed)
        vector = 2.0 * torch.rand(parameter_count, generator=generator, dtype=torch.float64, device=device) - 1.0
        bank.append(vector)
        manifest.append({"sample_id": sample_id, "phase_seed": seed, "phase_sha256": vector_hash(vector)})
    return bank, manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=10)
    parser.add_argument("--K", type=int, default=5)
    parser.add_argument("--grid", type=int, default=29)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--reference-sample", type=int, default=0)
    parser.add_argument("--phase-seed", type=int, default=20260904)
    parser.add_argument("--hard-rank-rel-tol", type=float, default=1e-9)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    parser.add_argument("--out-dir", type=Path, default=Path("results/qfim_landscape"))
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.N, args.K, args.grid, args.samples = 5, 2, 3, 2
        args.reference_sample, args.device = 0, "cpu"
    if not (2 <= args.N and 0 < args.K < args.N):
        raise ValueError("invalid N,K")
    if args.grid < 2 or args.samples < 1 or not 0 <= args.reference_sample < args.samples:
        raise ValueError("invalid grid or phase-bank configuration")
    device = choose_device(args.device)
    torch.set_default_dtype(torch.float64)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    c = math.comb(args.N, args.K)
    horizon = math.ceil(2 * (c - 1) / (args.N - 1))
    parameter_count = horizon * (args.N - 1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.out_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    logger = make_logger(args.out_dir)
    bank, manifest = create_phase_bank(args.samples, parameter_count, args.phase_seed, device)
    np.savez_compressed(
        args.out_dir / "phase_bank.npz",
        **{
            f"sample_{item['sample_id']}_seed_{item['phase_seed']}": bank[item["sample_id"]].detach().cpu().numpy()
            for item in manifest
        },
    )
    atomic_write(args.out_dir / "phase_bank.json", json.dumps(manifest, indent=2) + "\n")
    contract = {
        "claim": "QFIM participation-ratio landscape at a fixed structural horizon under a declared phase-vector bank.",
        "shared_inputs": {
            "N": args.N,
            "K": args.K,
            "C": c,
            "T": horizon,
            "parameterization": "last_zero",
            "phase_vectors": args.samples,
            "reference_sample": args.reference_sample,
            "grid": f"{args.grid}x{args.grid} over [0, pi]^2",
            "precision": "float64/complex128",
            "device": str(device),
            "tf32": False,
        },
        "claim_limit": "The displayed PR is a local QFIM diagnostic at the persisted reference vector; robustness statistics describe the declared finite phase bank.",
    }
    config = {
        "created_at_utc": utc_now(),
        "run_name": RUN_NAME,
        "N": args.N,
        "K": args.K,
        "C": c,
        "T": horizon,
        "parameter_count": parameter_count,
        "grid": args.grid,
        "samples": args.samples,
        "reference_sample": args.reference_sample,
        "phase_seed": args.phase_seed,
        "hard_rank_rel_tol": args.hard_rank_rel_tol,
        "device": str(device),
        "precision": "float64/complex128",
        "comparison_contract": contract,
        "smoke": args.smoke,
    }
    config_path = args.out_dir / "config.json"
    if config_path.exists():
        old = json.loads(config_path.read_text())
        old.pop("created_at_utc", None)
        if old != {key: value for key, value in config.items() if key != "created_at_utc"}:
            raise ValueError("existing config differs; choose a fresh output directory")
    else:
        atomic_write(config_path, json.dumps(config, indent=2, sort_keys=True) + "\n")
    rows = load_csv(checkpoint_dir / "samples.csv", SAMPLE_FIELDS)
    done = {(int(row["grid_index_sh"]), int(row["grid_index_in"]), int(row["sample_id"])) for row in rows}
    logger.info(
        "start N=%d K=%d C=%d T=%d grid=%d samples=%d device=%s existing_rows=%d",
        args.N,
        args.K,
        c,
        horizon,
        args.grid,
        args.samples,
        device,
        len(rows),
    )
    gamma = np.linspace(0.0, math.pi, args.grid)
    _, basis = build_M(args.N, args.K, 1.0, 1.0)
    phase_mask = make_phase_mask(basis, args.N, device=device).to(torch.float64)
    c0 = make_c0(basis, args.K, device=device).to(torch.complex128)
    for index_sh, gamma_sh in enumerate(gamma):
        for index_in, gamma_in in enumerate(gamma):
            pending = [sample_id for sample_id in range(args.samples) if (index_sh, index_in, sample_id) not in done]
            if not pending:
                continue
            matrix_np, _ = build_M(args.N, args.K, float(gamma_sh), float(gamma_in))
            matrix = torch.tensor(matrix_np, dtype=torch.complex128, device=device)

            def state_fn(theta: torch.Tensor) -> torch.Tensor:
                return state_from_flat(
                    theta, T=horizon, n_qubits=args.N, mode="last_zero", M=matrix, phase_mask=phase_mask, c0=c0
                )

            for sample_id in pending:
                state, jacobian = exact_state_jacobian(state_fn, bank[sample_id])
                stats = spectrum_stats(direct_qfim(state, jacobian), rel_tol=args.hard_rank_rel_tol)
                row = {
                    "N": args.N,
                    "K": args.K,
                    "C": c,
                    "T": horizon,
                    "parameterization": "last_zero",
                    "grid_index_sh": index_sh,
                    "grid_index_in": index_in,
                    "gamma_sh": float(gamma_sh),
                    "gamma_in": float(gamma_in),
                    "sample_id": sample_id,
                    "phase_seed": manifest[sample_id]["phase_seed"],
                    "phase_sha256": manifest[sample_id]["phase_sha256"],
                    "hard_rank": stats.hard_rank,
                    "PR": stats.effective_rank,
                    "cv2": (stats.hard_rank / stats.effective_rank - 1.0) if stats.effective_rank > 0 else "",
                    "chi_F": stats.condition,
                    "completed_at_utc": utc_now(),
                }
                rows.append(row)
                done.add((index_sh, index_in, sample_id))
                write_csv_atomic(checkpoint_dir / "samples.csv", SAMPLE_FIELDS, rows)
            logger.info("completed grid=(%d,%d) rows=%d", index_sh, index_in, len(rows))
    if len(rows) != args.grid * args.grid * args.samples:
        raise RuntimeError("phase-bank landscape is incomplete")
    reference = []
    robust_groups: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        key = row["gamma_sh"], row["gamma_in"]
        robust_groups.setdefault(key, []).append(float(row["PR"]))
        if int(row["sample_id"]) == args.reference_sample:
            reference.append({field: row[field] for field in REFERENCE_FIELDS})
    robustness = []
    for (gamma_sh, gamma_in), values in robust_groups.items():
        array = np.asarray(values, dtype=float)
        robustness.append(
            {
                "gamma_sh": gamma_sh,
                "gamma_in": gamma_in,
                "PR_mean": float(array.mean()),
                "PR_median": float(np.median(array)),
                "PR_min": float(array.min()),
                "PR_max": float(array.max()),
                "PR_iqr": float(np.quantile(array, 0.75) - np.quantile(array, 0.25)),
                "samples": len(array),
            }
        )
    write_csv_atomic(args.out_dir / "reference_landscape.csv", REFERENCE_FIELDS, reference)
    write_csv_atomic(args.out_dir / "robustness.csv", ROBUSTNESS_FIELDS, robustness)
    summary = {
        "N": args.N,
        "K": args.K,
        "C": c,
        "T": horizon,
        "grid_shape": [args.grid, args.grid],
        "samples": args.samples,
        "reference_sample": args.reference_sample,
        "raw_sample_rows": len(rows),
        "reference_rows": len(reference),
        "robustness_rows": len(robustness),
        "completed_at_utc": utc_now(),
    }
    atomic_write(args.out_dir / "summary.json", json.dumps(summary, indent=2) + "\n")
    logger.info("complete raw_rows=%d reference_rows=%d", len(rows), len(reference))


if __name__ == "__main__":
    main()
