#!/usr/bin/env python
"""Matched full-horizon publication reruns for Figs. 5 and 6.

Every condition is optimized at every horizon in its predeclared scan range.
The raw checkpoint records the final fidelity of every cold restart.  The
analysis then derives three observed horizon summaries per target/sample and
optimizer seed bank: the first threshold crossing, the earliest peak, and the
first stable plateau relative to the maximum fidelity seen in the full scan.

Two comparison contracts are implemented:
  fig5: one Dicke-only protocol for diagonal and asymmetric radial detunings;
  fig6: one all-target protocol for Dicke, Haar, phase-uniform, random-sign,
        and random-positive targets at generic and near-commensurate anchors.

All reported quantities are optimizer-dependent observations, never intrinsic
minimum or convergence times.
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
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.control import make_c0, make_phase_mask  # noqa: E402
from src.physics import build_M  # noqa: E402

RUN_NAME = "publication_full_curves"
PI2 = math.pi / 2.0
CURVE_FIELDS = [
    "study",
    "protocol_id",
    "N",
    "K",
    "C",
    "coupling",
    "gamma_sh",
    "gamma_in",
    "ray",
    "vsh_unit",
    "vin_unit",
    "eps",
    "target_class",
    "target_index",
    "target_seed",
    "target_sha256",
    "seed_bank",
    "restart",
    "optimizer_seed",
    "T_evaluated",
    "T_cap",
    "threshold",
    "fidelity_observed_optimizer_dependent",
    "epochs",
    "completed_at_utc",
]
SUMMARY_FIELDS = [
    "study",
    "protocol_id",
    "N",
    "K",
    "C",
    "coupling",
    "gamma_sh",
    "gamma_in",
    "ray",
    "vsh_unit",
    "vin_unit",
    "eps",
    "target_class",
    "target_index",
    "target_seed",
    "target_sha256",
    "seed_bank",
    "threshold",
    "T_cap",
    "horizons_evaluated",
    "T_first_threshold_observed",
    "fidelity_at_first_threshold_observed",
    "F_peak_observed",
    "T_peak_earliest_observed",
    "T_plateau_observed",
    "plateau_tolerance",
    "plateau_window",
    "plateau_status",
    "completed_at_utc",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_write_text(path: Path, content: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def write_csv_atomic(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def load_csv(path: Path, fields: list[str]) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != fields:
            raise ValueError(f"unexpected schema in {path}: {reader.fieldnames}")
        return list(reader)


def parse_systems(value: str) -> list[tuple[int, int]]:
    systems: list[tuple[int, int]] = []
    for item in value.split(";"):
        if not item.strip():
            continue
        n_text, k_text = item.split(",")
        pair = int(n_text), int(k_text)
        if not (2 <= pair[0] and 0 < pair[1] < pair[0]):
            raise argparse.ArgumentTypeError(f"invalid sector {item}")
        if pair in systems:
            raise argparse.ArgumentTypeError(f"duplicate sector {item}")
        systems.append(pair)
    if not systems:
        raise argparse.ArgumentTypeError("at least one system is required")
    return systems


def parse_floats(value: str) -> list[float]:
    result = [float(item) for item in value.split(",") if item.strip()]
    if not result or any(not math.isfinite(item) or item <= 0.0 for item in result):
        raise argparse.ArgumentTypeError("need finite positive values")
    if len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("values must be distinct")
    return result


def parse_rays(value: str) -> list[tuple[str, float, float]]:
    rays: list[tuple[str, float, float]] = []
    for item in value.split(";"):
        if not item.strip():
            continue
        sh_text, in_text = item.split(":")
        sh, inn = float(sh_text), float(in_text)
        norm = math.hypot(sh, inn)
        if norm == 0.0 or inn == 0.0:
            raise argparse.ArgumentTypeError(f"ray {item} is invalid or lies on the obstructed axis")
        rays.append((item, sh / norm, inn / norm))
    if not rays:
        raise argparse.ArgumentTypeError("at least one nonobstructed ray is required")
    return rays


def choose_device(requested: str) -> torch.device:
    resolved = "cuda" if requested == "auto" and torch.cuda.is_available() else requested
    if requested == "auto" and not torch.cuda.is_available():
        resolved = "cpu"
    if resolved == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(resolved)


def vector_hash(vector: np.ndarray) -> str:
    array = np.ascontiguousarray(vector, dtype=np.complex128)
    return hashlib.sha256(array.view(np.float64).tobytes()).hexdigest()


def make_targets(c: int, count: int, seed: int) -> list[tuple[str, int, np.ndarray, int]]:
    """Build and persist the one deterministic plus four random target ensembles."""
    rng = np.random.default_rng(seed)
    targets: list[tuple[str, int, np.ndarray, int]] = [
        ("dicke", 0, np.full(c, 1.0 / math.sqrt(c), dtype=np.complex128), seed)
    ]
    for index in range(count):
        phase = rng.uniform(0.0, 2.0 * math.pi, size=c)
        targets.append(("phase_uniform", index, np.exp(1j * phase) / math.sqrt(c), seed))
    for index in range(count):
        sign = rng.choice(np.asarray([-1.0, 1.0]), size=c)
        targets.append(("random_sign", index, sign.astype(np.complex128) / math.sqrt(c), seed))
    for index in range(count):
        amplitude = rng.random(c)
        amplitude /= np.linalg.norm(amplitude)
        targets.append(("random_positive", index, amplitude.astype(np.complex128), seed))
    for index in range(count):
        vector = rng.normal(size=c) + 1j * rng.normal(size=c)
        vector /= np.linalg.norm(vector)
        targets.append(("haar", index, vector.astype(np.complex128), seed))
    return targets


def make_logger(out_dir: Path) -> logging.Logger:
    logger = logging.getLogger(f"{RUN_NAME}.{out_dir.resolve()}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.FileHandler(out_dir / f"{RUN_NAME}.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)sZ %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%S"))
        logger.addHandler(handler)
    return logger


def batched_fidelities(
    theta: torch.Tensor,
    matrices: torch.Tensor,
    mask_transpose: torch.Tensor,
    c0: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Final fidelities for [cell, seed bank, restart] in the last-zero gauge."""
    cells, seed_banks, restarts, horizon, _ = theta.shape
    zero = torch.zeros(cells, seed_banks, restarts, horizon, 1, dtype=torch.float64, device=theta.device)
    theta_full = torch.cat((theta, zero), dim=-1)
    dimension = matrices.shape[-1]
    state = c0.view(1, 1, 1, dimension).expand(cells, seed_banks, restarts, dimension).clone()
    for t in range(horizon):
        values = theta_full[:, :, :, t, :]
        phase = values @ mask_transpose - 0.5 * values.sum(dim=-1, keepdim=True)
        state = torch.einsum("cij,csrj->csri", matrices, state)
        state = torch.exp(1j * phase.to(torch.complex128)) * state
    overlap = torch.einsum("csri,ci->csr", state, targets.conj())
    return overlap.abs().square().real


def optimize_horizon(
    *,
    matrices: torch.Tensor,
    mask_transpose: torch.Tensor,
    c0: torch.Tensor,
    targets: torch.Tensor,
    horizon: int,
    n_qubits: int,
    seed_banks: int,
    restarts: int,
    epochs: int,
    learning_rate: float,
    init_scale: float,
    base_seed: int,
) -> torch.Tensor:
    """Run a fixed, common Adam budget and return one fidelity per restart."""
    cells = matrices.shape[0]
    generator = torch.Generator(device=matrices.device).manual_seed(base_seed)
    theta = init_scale * torch.randn(
        cells,
        seed_banks,
        restarts,
        horizon,
        n_qubits - 1,
        generator=generator,
        dtype=torch.float64,
        device=matrices.device,
    )
    theta[:, :, 0] = 0.0
    theta.requires_grad_(True)
    optimizer = torch.optim.Adam([theta], lr=learning_rate)
    best = batched_fidelities(theta, matrices, mask_transpose, c0, targets).detach()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        fidelity = batched_fidelities(theta, matrices, mask_transpose, c0, targets)
        if not torch.isfinite(fidelity).all():
            raise FloatingPointError("non-finite fidelity")
        (1.0 - fidelity).sum().backward()
        optimizer.step()
        with torch.no_grad():
            best = torch.maximum(best, fidelity)
    return best.detach()


def fig5_cells(args: argparse.Namespace, n: int, k: int) -> list[dict[str, Any]]:
    cells = []
    for ray, vsh, vin in args.rays_parsed:
        for eps in args.eps_parsed:
            cells.append(
                {
                    "coupling": "nearcomm_radial",
                    "gamma_sh": PI2 - eps * vsh,
                    "gamma_in": PI2 - eps * vin,
                    "ray": ray,
                    "vsh_unit": vsh,
                    "vin_unit": vin,
                    "eps": eps,
                    "target_class": "dicke",
                    "target_index": 0,
                    "target_seed": args.target_seed,
                    "target": np.full(math.comb(n, k), 1.0 / math.sqrt(math.comb(n, k)), dtype=np.complex128),
                    "T_cap": max(1, math.ceil(args.fig5_tau_cap / eps - 1e-12)),
                }
            )
    return cells


def fig6_cells(args: argparse.Namespace, n: int, k: int, out_dir: Path) -> list[dict[str, Any]]:
    c = math.comb(n, k)
    target_seed = args.target_seed + 31 * n + k
    targets = make_targets(c, args.targets_per_class, target_seed)
    np.savez_compressed(
        out_dir / f"targets_N{n}_K{k}.npz",
        **{f"{kind}__{index}__seed_{seed}": vector for kind, index, vector, seed in targets},
    )
    t_cap = max(1, math.ceil(args.fig6_kappa_cap * 2 * (c - 1) / (n - 1)))
    cells = []
    for coupling, gamma_sh, gamma_in in (("generic", 1.0, 1.0), ("nearcomm", 1.5, 1.5)):
        for kind, index, vector, seed in targets:
            cells.append(
                {
                    "coupling": coupling,
                    "gamma_sh": gamma_sh,
                    "gamma_in": gamma_in,
                    "ray": "",
                    "vsh_unit": "",
                    "vin_unit": "",
                    "eps": "",
                    "target_class": kind,
                    "target_index": index,
                    "target_seed": seed,
                    "target": vector,
                    "T_cap": t_cap,
                }
            )
    return cells


def row_key(row: dict[str, str]) -> tuple[str, ...]:
    return (
        row["study"],
        row["N"],
        row["K"],
        row["coupling"],
        row["ray"],
        row["eps"],
        row["target_class"],
        row["target_index"],
        row["seed_bank"],
        row["restart"],
        row["T_evaluated"],
    )


def seed_for(args: argparse.Namespace, n: int, k: int, horizon: int) -> int:
    return args.base_seed + 1_000_003 * horizon + 10_007 * n + 1_009 * k


def write_summary(args: argparse.Namespace, curve_rows: list[dict[str, str]], out_dir: Path) -> None:
    grouped: dict[tuple[str, ...], dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    example: dict[tuple[str, ...], dict[str, str]] = {}
    for row in curve_rows:
        key = tuple(
            row[field]
            for field in (
                "study",
                "protocol_id",
                "N",
                "K",
                "C",
                "coupling",
                "gamma_sh",
                "gamma_in",
                "ray",
                "vsh_unit",
                "vin_unit",
                "eps",
                "target_class",
                "target_index",
                "target_seed",
                "target_sha256",
                "seed_bank",
            )
        )
        grouped[key][int(row["T_evaluated"])].append(float(row["fidelity_observed_optimizer_dependent"]))
        example[key] = row
    summaries: list[dict[str, Any]] = []
    for key, by_horizon in grouped.items():
        first = example[key]
        horizons = sorted(by_horizon)
        best = {horizon: max(by_horizon[horizon]) for horizon in horizons}
        peak = max(best.values())
        peak_horizon = min(horizon for horizon in horizons if best[horizon] == peak)
        first_crossing = next((horizon for horizon in horizons if best[horizon] >= args.threshold), None)
        plateau = None
        for index, horizon in enumerate(horizons):
            window = horizons[index : index + args.plateau_window]
            if len(window) == args.plateau_window and all(
                best[item] >= peak - args.plateau_tolerance for item in window
            ):
                plateau = horizon
                break
        summaries.append(
            {
                **{
                    field: first[field]
                    for field in (
                        "study",
                        "protocol_id",
                        "N",
                        "K",
                        "C",
                        "coupling",
                        "gamma_sh",
                        "gamma_in",
                        "ray",
                        "vsh_unit",
                        "vin_unit",
                        "eps",
                        "target_class",
                        "target_index",
                        "target_seed",
                        "target_sha256",
                        "seed_bank",
                    )
                },
                "threshold": args.threshold,
                "T_cap": first["T_cap"],
                "horizons_evaluated": len(horizons),
                "T_first_threshold_observed": "" if first_crossing is None else first_crossing,
                "fidelity_at_first_threshold_observed": "" if first_crossing is None else best[first_crossing],
                "F_peak_observed": peak,
                "T_peak_earliest_observed": peak_horizon,
                "T_plateau_observed": "" if plateau is None else plateau,
                "plateau_tolerance": args.plateau_tolerance,
                "plateau_window": args.plateau_window,
                "plateau_status": "plateau_found" if plateau is not None else "no_plateau_within_scan",
                "completed_at_utc": utc_now(),
            }
        )
    write_csv_atomic(out_dir / "summary.csv", SUMMARY_FIELDS, summaries)
    status = {
        "study": args.study,
        "protocol_id": args.protocol_id,
        "curve_rows": len(curve_rows),
        "summary_rows": len(summaries),
        "threshold": args.threshold,
        "plateau_tolerance": args.plateau_tolerance,
        "plateau_window": args.plateau_window,
        "completed_at_utc": utc_now(),
    }
    atomic_write_text(out_dir / "summary.json", json.dumps(status, indent=2) + "\n")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", choices=["fig5", "fig6"], required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--systems", default="8,4;9,4;10,5;11,5")
    p.add_argument("--rays", default="1:1;1:2;1:4;2:1;4:1")
    p.add_argument("--eps", default="0.05,0.04,0.03,0.02,0.01")
    p.add_argument("--fig5-tau-cap", type=float, default=1.6)
    p.add_argument("--fig6-kappa-cap", type=float, default=2.0)
    p.add_argument("--targets-per-class", type=int, default=8)
    p.add_argument("--seed-banks", type=int, default=4)
    p.add_argument("--restarts", type=int, default=8)
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--init-scale", type=float, default=0.25)
    p.add_argument("--threshold", type=float, default=0.98)
    p.add_argument("--plateau-tolerance", type=float, default=0.005)
    p.add_argument("--plateau-window", type=int, default=3)
    p.add_argument("--target-seed", type=int, default=20260904)
    p.add_argument("--base-seed", type=int, default=9042026)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    p.add_argument("--protocol-id", default="pub-fullcurve-v1")
    p.add_argument("--smoke", action="store_true")
    return p


def main() -> None:
    args = parser().parse_args()
    args.systems_parsed = parse_systems(args.systems)
    args.rays_parsed = parse_rays(args.rays)
    args.eps_parsed = parse_floats(args.eps)
    if args.smoke:
        args.systems_parsed = [(5, 2)]
        args.rays_parsed = [("1:1", 1 / math.sqrt(2), 1 / math.sqrt(2))]
        args.eps_parsed = [0.1]
        args.targets_per_class = 1
        args.seed_banks, args.restarts, args.epochs = 1, 2, 4
        args.fig5_tau_cap, args.fig6_kappa_cap = 0.2, 0.2
    if not (0.0 < args.threshold <= 1.0):
        raise ValueError("threshold must lie in (0, 1]")
    if min(args.seed_banks, args.restarts, args.epochs, args.plateau_window, args.targets_per_class) < 1:
        raise ValueError("counts must be positive")
    if args.lr <= 0.0 or args.init_scale < 0.0 or args.plateau_tolerance < 0.0:
        raise ValueError("invalid optimizer or plateau parameter")
    device = choose_device(args.device)
    torch.set_default_dtype(torch.float64)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "checkpoints").mkdir(exist_ok=True)
    logger = make_logger(args.out_dir)
    contract = {
        "claim": "Observed full-horizon fidelity curves and derived threshold, peak, and plateau horizons.",
        "comparison_arms": "Fig. 5: rays and detunings; Fig. 6: target classes and two coupling anchors.",
        "shared_protocol": {
            "dtype": "float64/complex128",
            "device": str(device),
            "optimizer": "batched Adam",
            "epochs_per_horizon": args.epochs,
            "learning_rate": args.lr,
            "cold_restarts": args.restarts,
            "seed_banks": args.seed_banks,
            "initialization": "restart 0 zero; remaining restarts Gaussian with stated scale",
            "threshold": args.threshold,
            "horizon_search": "complete integer scan to a predeclared cap; no cell retires at first threshold crossing",
        },
        "intentional_differences": "Fig. 5 changes detuning ray and radius. Fig. 6 changes target vector and coupling anchor.",
        "claim_limit": "All horizons and fidelities are optimizer-dependent observations, not intrinsic minimum or convergence times.",
    }
    run_parameters = {
        "run_name": RUN_NAME,
        "study": args.study,
        "protocol_id": args.protocol_id,
        "systems": [list(item) for item in args.systems_parsed],
        "rays": [{"label": x[0], "vsh_unit": x[1], "vin_unit": x[2]} for x in args.rays_parsed],
        "eps": args.eps_parsed,
        "fig5_tau_cap": args.fig5_tau_cap,
        "fig6_kappa_cap": args.fig6_kappa_cap,
        "targets_per_class": args.targets_per_class,
        "seed_banks": args.seed_banks,
        "restarts": args.restarts,
        "epochs": args.epochs,
        "lr": args.lr,
        "init_scale": args.init_scale,
        "threshold": args.threshold,
        "plateau_tolerance": args.plateau_tolerance,
        "plateau_window": args.plateau_window,
        "target_seed": args.target_seed,
        "base_seed": args.base_seed,
        "device": str(device),
        "precision": "float64/complex128",
        "tf32": False,
        "comparison_contract": contract,
        "smoke": args.smoke,
    }
    config_path = args.out_dir / "config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text())
        existing.pop("created_at_utc", None)
        if existing != run_parameters:
            raise ValueError("existing config differs; choose a fresh output directory")
    else:
        config = {"created_at_utc": utc_now(), **run_parameters}
        atomic_write_text(config_path, json.dumps(config, indent=2, sort_keys=True) + "\n")
    curve_path = args.out_dir / "checkpoints" / "curves.csv"
    curve_rows = load_csv(curve_path, CURVE_FIELDS)
    done = {row_key(row) for row in curve_rows}
    logger.info("start study=%s device=%s existing_rows=%d", args.study, device, len(curve_rows))
    for n, k in args.systems_parsed:
        c = math.comb(n, k)
        cells = fig5_cells(args, n, k) if args.study == "fig5" else fig6_cells(args, n, k, args.out_dir)
        for cell in cells:
            cell["target_sha256"] = vector_hash(cell["target"])
        matrix_cache: dict[tuple[float, float], torch.Tensor] = {}
        for cell in cells:
            key = float(cell["gamma_sh"]), float(cell["gamma_in"])
            if key not in matrix_cache:
                matrix_np, basis = build_M(n, k, *key)
                matrix_cache[key] = torch.tensor(matrix_np, dtype=torch.complex128, device=device)
        _, basis = build_M(n, k, 1.0, 1.0)
        mask_transpose = make_phase_mask(basis, n, device=device).to(torch.float64).transpose(0, 1).contiguous()
        c0 = make_c0(basis, k, device=device).to(torch.complex128)
        max_horizon = max(int(cell["T_cap"]) for cell in cells)
        logger.info("sector D(%d,%d) cells=%d max_horizon=%d", n, k, len(cells), max_horizon)
        for horizon in range(1, max_horizon + 1):
            active = [cell for cell in cells if int(cell["T_cap"]) >= horizon]
            if not active:
                continue
            expected = {
                (
                    args.study,
                    str(n),
                    str(k),
                    cell["coupling"],
                    str(cell["ray"]),
                    str(cell["eps"]),
                    cell["target_class"],
                    str(cell["target_index"]),
                    str(seed_bank),
                    str(restart),
                    str(horizon),
                )
                for cell in active
                for seed_bank in range(args.seed_banks)
                for restart in range(args.restarts)
            }
            if expected.issubset(done):
                logger.info("resume D(%d,%d) T=%d", n, k, horizon)
                continue
            matrices = torch.stack(
                [matrix_cache[(float(cell["gamma_sh"]), float(cell["gamma_in"]))] for cell in active]
            )
            targets = torch.stack(
                [torch.tensor(cell["target"], dtype=torch.complex128, device=device) for cell in active]
            )
            fidelity = (
                optimize_horizon(
                    matrices=matrices,
                    mask_transpose=mask_transpose,
                    c0=c0,
                    targets=targets,
                    horizon=horizon,
                    n_qubits=n,
                    seed_banks=args.seed_banks,
                    restarts=args.restarts,
                    epochs=args.epochs,
                    learning_rate=args.lr,
                    init_scale=args.init_scale,
                    base_seed=seed_for(args, n, k, horizon),
                )
                .cpu()
                .numpy()
            )
            for cell_index, cell in enumerate(active):
                for seed_bank in range(args.seed_banks):
                    for restart in range(args.restarts):
                        row = {
                            "study": args.study,
                            "protocol_id": args.protocol_id,
                            "N": n,
                            "K": k,
                            "C": c,
                            "coupling": cell["coupling"],
                            "gamma_sh": cell["gamma_sh"],
                            "gamma_in": cell["gamma_in"],
                            "ray": cell["ray"],
                            "vsh_unit": cell["vsh_unit"],
                            "vin_unit": cell["vin_unit"],
                            "eps": cell["eps"],
                            "target_class": cell["target_class"],
                            "target_index": cell["target_index"],
                            "target_seed": cell["target_seed"],
                            "target_sha256": cell["target_sha256"],
                            "seed_bank": seed_bank,
                            "restart": restart,
                            "optimizer_seed": seed_for(args, n, k, horizon),
                            "T_evaluated": horizon,
                            "T_cap": cell["T_cap"],
                            "threshold": args.threshold,
                            "fidelity_observed_optimizer_dependent": float(fidelity[cell_index, seed_bank, restart]),
                            "epochs": args.epochs,
                            "completed_at_utc": utc_now(),
                        }
                        key = row_key({name: str(value) for name, value in row.items()})
                        if key not in done:
                            curve_rows.append(row)
                            done.add(key)
            write_csv_atomic(curve_path, CURVE_FIELDS, curve_rows)
            logger.info("completed D(%d,%d) T=%d active_cells=%d rows=%d", n, k, horizon, len(active), len(curve_rows))
    write_summary(args, curve_rows, args.out_dir)
    logger.info("complete study=%s rows=%d", args.study, len(curve_rows))


if __name__ == "__main__":
    main()
