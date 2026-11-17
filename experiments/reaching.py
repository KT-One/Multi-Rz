#!/usr/bin/env python
"""Campaign R1 — predictive-QFIM ladder data generation (rep-03_03).

DATA ONLY. No manuscript writing, no claim-fitting. One sweep produces every
number the A0/A1/B/C ladder needs; the framing decision (TODO #1) is made later
from these CSVs.

For each (system N,K) x (coupling gamma, tagged by regime) we produce:

  1. STRUCTURAL QFIM (pre-optimization) at each horizon T on the grid, under a
     control ensemble {zero (= passive), random x M}.  Gives PR_str, hard_rank,
     CV^2, lambda_min+, chi_F = lambda_max/lambda_min+, log det'.
       -> A0  regime classification from the spectrum alone
       -> A1  the *predictor*  PR_str(gamma;N,K)  (evaluated before optimization)
       -> C   conditioning diagnostic;  #9 CV^2 (MP vs spiked);  #10 chi_F/logdet

  2. REACHING SCAN: R independent restarts (restart 0 = zero init) with Adam+LBFGS.
     Records per-restart final F, epochs, and steps-to-0.98 (convergence proxy).
       -> A1  reaching horizon  T_hat_min(threshold)  (the thing PR_str must predict)
       -> B   success probability + convergence rate
       -> #7  restart spread; thresholds {0.95,0.98,0.99,0.999} read off one scan

Regime coverage (why): generic PR ~ C-1 (little dynamic range), near-comm PR << C-1
(the *source* of predictive dynamic range and the C-dependent sign risk flagged in
the plan), exact-comm PR -> 0 (F_max = 1/C singular boundary).  kappa_hard is
gamma-BLIND, so any regime separation is evidence the QFIM adds information.

Outputs (checkpointed, resumable) -> results/reaching/:
  structural_qfim.csv, reaching_runs.csv, reaching_summary.csv, tmin_table.csv
Everything is append-with-flush + resume-by-key, so an interrupted overnight run
resumes exactly where it stopped.

Reuses the independently validated primitives from req-03_01 (state_from_flat,
exact_state_jacobian, direct_qfim) and NEVER writes to src/ or analysis/.

Example (tiny dry run, seconds):
  uv run python -m experiments.reaching \
      --systems '6,3' --couplings 'gen11,1.0,1.0;near150,1.5,1.5' \
      --t-points 4 --restarts 2 --qfim-samples 1 --epochs 300 \
      --out-dir results/dry_run
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.physics import build_M
from src.control import make_c0, make_phase_mask
from experiments.geometry import direct_qfim, exact_state_jacobian, hutchinson_qfim_traces, state_from_flat
from experiments.metrics import fidelity


# --------------------------------------------------------------------------- #
# regime tagging from coupling-label prefix
# --------------------------------------------------------------------------- #
def regime_of(label: str) -> str:
    if label.startswith("gen"):
        return "generic"
    if label.startswith("near"):
        return "nearcomm"
    if label.startswith("exact"):
        return "exactcomm"
    return "other"


PI2 = math.pi / 2


DEFAULT_COUPLINGS = (
    "gen11,1.0,1.0;gen1208,1.2,0.8;gen0913,0.9,1.3;gen0711,0.7,1.1;"
    "near145,1.45,1.45;near150,1.5,1.5;"
    "exactpi2,1.5707963267948966,1.5707963267948966"
)
DEFAULT_SYSTEMS = "8,4;9,4;10,5;11,5"


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #
def parse_systems(value: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for item in value.split(";"):
        item = item.strip()
        if not item:
            continue
        n, k = (int(x) for x in item.split(","))
        if not 1 <= k <= n - 1:
            raise ValueError(f"require 1<=K<=N-1, got N={n},K={k}")
        out.append((n, k))
    if not out:
        raise ValueError("need >=1 system")
    return out


def parse_couplings(value: str) -> list[tuple[str, float, float]]:
    out: list[tuple[str, float, float]] = []
    for item in value.split(";"):
        item = item.strip()
        if not item:
            continue
        parts = [p.strip() for p in item.split(",")]
        if len(parts) != 3:
            raise ValueError(f"coupling must be label,gsh,gin; got {item!r}")
        out.append((parts[0], float(parts[1]), float(parts[2])))
    if not out:
        raise ValueError("need >=1 coupling")
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--systems", default=DEFAULT_SYSTEMS, help="'N,K;N,K;...'")
    p.add_argument(
        "--couplings", default=DEFAULT_COUPLINGS, help="'label,gsh,gin;...' (prefix gen/near/exact sets regime)"
    )
    p.add_argument("--restarts", type=int, default=8)
    p.add_argument(
        "--qfim-samples", type=int, default=4, help="random structural-QFIM samples (plus the zero/passive control)"
    )
    p.add_argument("--thresholds", default="0.95,0.98,0.99,0.999")
    p.add_argument("--t-points", type=int, default=11, help="horizons per generic/near grid")
    # regime-specific kappa_hard ranges (near-comm reaches at much lower kappa_hard)
    p.add_argument("--kgen-lo", type=float, default=0.30)
    p.add_argument("--kgen-hi", type=float, default=1.10)
    p.add_argument("--knear-lo", type=float, default=0.05)
    p.add_argument(
        "--knear-hi", type=float, default=0.80
    )  # wide enough to bracket T_hat even if near-comm is NOT faster (sign risk)
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--lr", type=float, default=2e-2)
    p.add_argument("--lbfgs-steps", type=int, default=100)
    p.add_argument("--patience", type=int, default=300)
    p.add_argument("--init-scale", type=float, default=0.25)
    p.add_argument(
        "--conv-threshold",
        type=float,
        default=0.98,
        help="reference threshold for the steps-to-reach convergence proxy",
    )
    p.add_argument(
        "--qfim-exact-max",
        type=int,
        default=1000,
        help="exact structural QFIM up to this C; above -> matrix-free Hutchinson (exact OOMs ~C>=1716)",
    )
    p.add_argument(
        "--hutchinson-probes", type=int, default=32, help="Rademacher probes for matrix-free PR_str at large C"
    )
    # circular scan around the commensurate center (pi/2,pi/2); overrides --couplings if set
    p.add_argument(
        "--circular-radii",
        default="",
        help="comma delta radii; build circular couplings gsh=pi/2-d cos(phi), gin=pi/2-d sin(phi)",
    )
    p.add_argument(
        "--circular-angles-deg",
        default="0,30,45,60,90",
        help="angles phi (deg) for the circular scan (0=gin-axis defect line, 90=gsh-axis free line)",
    )
    p.add_argument(
        "--circular-near-thresh",
        type=float,
        default=0.15,
        help="radius<=thresh tagged nearcomm (dense int-T); above tagged generic",
    )
    p.add_argument(
        "--dense-near-intT",
        action="store_true",
        help="near-comm couplings scan EVERY integer T up to the near-cap horizon (exact T_hat, fixes quantization)",
    )
    p.add_argument(
        "--near-cap-kappa",
        type=float,
        default=0.60,
        help="upper horizon (kappa_hard) for the near-comm dense integer-T scan",
    )
    p.add_argument("--seed", type=int, default=120312)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--out-dir", default="results/reaching")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# io helpers
# --------------------------------------------------------------------------- #
def append_csv(path: Path, row: dict, fieldnames: list[str]) -> None:
    exists = path.exists()
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow(row)
        fh.flush()


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------- #
# horizon grid
# --------------------------------------------------------------------------- #
def horizon_grid(N: int, K: int, regime: str, a: argparse.Namespace) -> list[int]:
    C = math.comb(N, K)
    tcm1 = 2 * (C - 1)
    if regime == "nearcomm" and getattr(a, "dense_near_intT", False):
        Tcap = round(a.near_cap_kappa * tcm1 / (N - 1))
        return list(range(2, max(3, Tcap) + 1))  # every integer T -> exact T_hat
    if regime == "exactcomm":
        kappas = np.array([0.3, 0.6, 0.9, 1.1])
    elif regime == "nearcomm":
        kappas = np.linspace(a.knear_lo, a.knear_hi, a.t_points)
    else:  # generic / other
        kappas = np.linspace(a.kgen_lo, a.kgen_hi, a.t_points)
    Ts = sorted({int(round(k * tcm1 / (N - 1))) for k in kappas})
    return [t for t in Ts if t >= 2]


def build_couplings(a: argparse.Namespace) -> list[tuple[str, float, float]]:
    """Circular scan around (pi/2,pi/2) if --circular-radii set, else parse --couplings."""
    if not a.circular_radii.strip():
        return parse_couplings(a.couplings)
    radii = [float(x) for x in a.circular_radii.split(",") if x.strip()]
    angles = [float(x) for x in a.circular_angles_deg.split(",") if x.strip()]
    out: list[tuple[str, float, float]] = []
    seen: set[tuple[float, float]] = set()
    for d in radii:
        for phi in angles:
            gsh = PI2 - d * math.cos(math.radians(phi))
            gin = PI2 - d * math.sin(math.radians(phi))
            key = (round(gsh, 6), round(gin, 6))
            if key in seen:
                continue
            seen.add(key)
            pref = "near" if d <= a.circular_near_thresh else "gen"
            lab = f"{pref}_r{d:.3f}_a{int(round(phi))}".replace(".", "p")
            out.append((lab, gsh, gin))
    return out


# --------------------------------------------------------------------------- #
# structural QFIM spectrum stats (one eigendecomposition, incl. logdet & CV^2)
# --------------------------------------------------------------------------- #
def structural_stats(qfim: torch.Tensor, rel_tol: float = 1e-10, abs_tol: float = 1e-14) -> dict:
    eig = torch.linalg.eigvalsh(0.5 * (qfim + qfim.transpose(0, 1))).real.clamp_min(0.0)
    lam_max = float(eig.max().item()) if eig.numel() else 0.0
    thr = max(abs_tol, rel_tol * lam_max)
    nz = eig[eig > thr]
    hard_rank = int(nz.numel())
    trace = float(eig.sum().item())
    trace2 = float(eig.square().sum().item())
    pr = (trace * trace / trace2) if trace2 > 0 else 0.0
    lam_min = float(nz.min().item()) if hard_rank else 0.0
    cond = (lam_max / lam_min) if lam_min > 0 else float("inf")
    cv2 = (hard_rank / pr - 1.0) if pr > 0 else float("nan")
    logdet_pos = float(torch.log(nz).sum().item()) if hard_rank else float("-inf")
    return dict(
        hard_rank=hard_rank,
        PR=pr,
        cv2=cv2,
        trace=trace,
        trace2=trace2,
        lambda_max=lam_max,
        lambda_min_pos=lam_min,
        chi_F=cond,
        logdet_pos=logdet_pos,
        threshold=thr,
    )


def compute_struct(state_fn, theta0, C, a, device, seed) -> dict:
    """Structural QFIM stats. Exact eigendecomposition up to qfim_exact_max;
    above it (or on CUDA OOM) fall back to matrix-free Hutchinson for PR only."""
    if C <= a.qfim_exact_max:
        try:
            c, Jc = exact_state_jacobian(state_fn, theta0)
            d = structural_stats(direct_qfim(c, Jc))
            d["method"] = "exact"
            d["pr_stderr"] = 0.0
            return d
        except (torch.cuda.OutOfMemoryError, RuntimeError):  # noqa: BLE001
            if device.type == "cuda":
                torch.cuda.empty_cache()
            # fall through to matrix-free
    h = hutchinson_qfim_traces(state_fn, theta0, probes=a.hutchinson_probes, seed=seed)
    nan = float("nan")
    return dict(
        hard_rank=-1,
        PR=h["qfim_effective_rank_est"],
        cv2=nan,
        trace=h["qfim_trace_est"],
        trace2=h["qfim_trace2_est"],
        lambda_max=nan,
        lambda_min_pos=nan,
        chi_F=nan,
        logdet_pos=nan,
        threshold=nan,
        method="hutchinson",
        pr_stderr=h["qfim_trace_stderr"],
    )


# --------------------------------------------------------------------------- #
# single-restart reaching optimization (Adam -> LBFGS), records convergence
# --------------------------------------------------------------------------- #
def optimize_once(state_fn, target, P, seed, zero_init, a: argparse.Namespace, device) -> tuple[float, int, int]:
    if zero_init:
        th = torch.zeros(P, dtype=torch.float64, device=device)
    else:
        g = torch.Generator(device=device).manual_seed(seed)
        th = a.init_scale * torch.randn(P, generator=g, dtype=torch.float64, device=device)
    th = th.requires_grad_(True)

    opt = torch.optim.Adam([th], lr=a.lr)
    best, stale, steps_to_conv = 0.0, 0, -1
    epochs_run = 0
    for e in range(a.epochs):
        opt.zero_grad(set_to_none=True)
        loss = 1.0 - fidelity(state_fn(th), target)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        loss.backward()
        opt.step()
        epochs_run = e + 1
        f_now = 1.0 - float(loss.item())
        if steps_to_conv < 0 and f_now >= a.conv_threshold:
            steps_to_conv = e + 1
        if f_now > best + 1e-12:
            best, stale = f_now, 0
        else:
            stale += 1
        if 1.0 - f_now < 1e-12 or stale >= a.patience:
            break

    if a.lbfgs_steps > 0:
        lb = torch.optim.LBFGS(
            [th],
            lr=1.0,
            max_iter=a.lbfgs_steps,
            tolerance_grad=1e-12,
            tolerance_change=1e-14,
            history_size=min(100, max(10, P)),
            line_search_fn="strong_wolfe",
        )

        def closure():
            lb.zero_grad(set_to_none=True)
            loss = 1.0 - fidelity(state_fn(th), target)
            loss.backward()
            return loss

        lb.step(closure)

    with torch.no_grad():
        f_final = float(fidelity(state_fn(th), target).item())
    return f_final, epochs_run, steps_to_conv


# --------------------------------------------------------------------------- #
# logging
# --------------------------------------------------------------------------- #
def setup_logger(out: Path) -> logging.Logger:
    log = logging.getLogger("reaching")
    log.handlers.clear()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(out / "reaching.log", mode="a")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)
    return log


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    a = parse_args()
    torch.set_default_dtype(torch.float64)
    systems = parse_systems(a.systems)
    couplings = build_couplings(a)
    thresholds = [float(x) for x in a.thresholds.split(",") if x.strip()]

    dev = a.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(dev)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cuda requested but not available")
    CDT = torch.complex128

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = setup_logger(out)
    cfg = vars(a) | {"device_resolved": dev, "systems": systems, "couplings": couplings, "thresholds": thresholds}
    (out / "config.json").write_text(json.dumps(cfg, indent=2, default=str) + "\n")
    log.info("START reaching: %s", json.dumps(cfg, default=str, sort_keys=True))

    struct_path = out / "structural_qfim.csv"
    runs_path = out / "reaching_runs.csv"
    summ_path = out / "reaching_summary.csv"
    tmin_path = out / "tmin_table.csv"

    struct_fields = [
        "N",
        "K",
        "C",
        "regime",
        "coupling",
        "gsh",
        "gin",
        "T",
        "kappa_hard",
        "ensemble",
        "sample",
        "seed",
        "param_count",
        "hard_rank",
        "PR",
        "cv2",
        "trace",
        "trace2",
        "lambda_max",
        "lambda_min_pos",
        "chi_F",
        "logdet_pos",
        "threshold",
        "method",
        "pr_stderr",
    ]
    runs_fields = [
        "N",
        "K",
        "C",
        "regime",
        "coupling",
        "gsh",
        "gin",
        "T",
        "kappa_hard",
        "restart",
        "seed",
        "init",
        "F",
        "epochs_run",
        "steps_to_conv",
        "elapsed_s",
    ]
    succ_cols = [f"succ_{t:g}" for t in thresholds]
    reach_cols = [f"reached_{t:g}" for t in thresholds]
    summ_fields = (
        [
            "N",
            "K",
            "C",
            "regime",
            "coupling",
            "gsh",
            "gin",
            "T",
            "kappa_hard",
            "n_restarts",
            "F_best",
            "F_mean",
            "F_median",
            "F_std",
            "F_min",
            "F_max",
            "steps_to_conv_median",
        ]
        + succ_cols
        + reach_cols
    )

    done_struct = {(r["N"], r["K"], r["coupling"], r["T"], r["ensemble"], r["sample"]) for r in read_rows(struct_path)}
    done_runs = {(r["N"], r["K"], r["coupling"], r["T"], r["restart"]) for r in read_rows(runs_path)}
    done_summ = {(r["N"], r["K"], r["coupling"], r["T"]) for r in read_rows(summ_path)}
    log.info("resume: %d struct rows, %d run rows, %d summary rows", len(done_struct), len(done_runs), len(done_summ))

    # count pending reaching runs for the progress bar
    total_runs = 0
    for N, K in systems:
        for clab, gsh, gin in couplings:
            total_runs += len(horizon_grid(N, K, regime_of(clab), a)) * a.restarts
    pending = total_runs - len(done_runs)
    bar = tqdm(total=max(pending, 0), desc="reaching runs", dynamic_ncols=True)

    for N, K in systems:
        C = math.comb(N, K)
        tcm1 = 2 * (C - 1)
        for clab, gsh, gin in couplings:
            regime = regime_of(clab)
            Ts = horizon_grid(N, K, regime, a)
            t0 = time.time()
            M_np, basis = build_M(N, K, gsh, gin)
            assert len(basis) == C
            M = torch.tensor(M_np, dtype=CDT, device=device)
            pm = make_phase_mask(basis, N, device=device).to(torch.float64)
            c0 = make_c0(basis, K, device=device).to(CDT)
            target = torch.ones(C, dtype=CDT, device=device)
            target = target / target.norm()
            log.info(
                "system D(%d,%d) C=%d coupling=%s (%.4f,%.4f) regime=%s Ts=%s built in %.1fs",
                N,
                K,
                C,
                clab,
                gsh,
                gin,
                regime,
                Ts,
                time.time() - t0,
            )

            for T in Ts:
                P = T * (N - 1)
                kappa_hard = round(T * (N - 1) / tcm1, 5)

                def state_fn(theta, _T=T):
                    return state_from_flat(theta, T=_T, n_qubits=N, mode="last_zero", M=M, phase_mask=pm, c0=c0)

                # ---- 1. structural QFIM (zero/passive + random ensemble) ----
                ensembles = [("zero", 0, torch.zeros(P, dtype=torch.float64, device=device))]
                for s in range(1, a.qfim_samples + 1):
                    sseed = a.seed + 7_000_000 * T + s
                    gg = torch.Generator(device=device).manual_seed(sseed)
                    ensembles.append(
                        ("random", s, a.init_scale * torch.randn(P, generator=gg, dtype=torch.float64, device=device))
                    )
                for ens, s, theta0 in ensembles:
                    key = (str(N), str(K), clab, str(T), ens, str(s))
                    if key in done_struct:
                        continue
                    hseed = a.seed + 7_000_000 * T + 13 * s
                    try:
                        st = compute_struct(state_fn, theta0, C, a, device, seed=hseed)
                    except Exception as exc:  # never kill the overnight run
                        log.warning("structural QFIM failed D(%d,%d) %s T=%d ens=%s: %r", N, K, clab, T, ens, exc)
                        continue
                    append_csv(
                        struct_path,
                        dict(
                            N=N,
                            K=K,
                            C=C,
                            regime=regime,
                            coupling=clab,
                            gsh=gsh,
                            gin=gin,
                            T=T,
                            kappa_hard=kappa_hard,
                            ensemble=ens,
                            sample=s,
                            seed=(0 if ens == "zero" else a.seed + 7_000_000 * T + s),
                            param_count=P,
                            **{
                                k: st[k]
                                for k in [
                                    "hard_rank",
                                    "PR",
                                    "cv2",
                                    "trace",
                                    "trace2",
                                    "lambda_max",
                                    "lambda_min_pos",
                                    "chi_F",
                                    "logdet_pos",
                                    "threshold",
                                    "method",
                                    "pr_stderr",
                                ]
                            },
                        ),
                        struct_fields,
                    )
                    done_struct.add(key)

                # ---- 2. reaching scan (per-restart) ----
                Fs: list[float] = []
                conv: list[int] = []
                for r in range(a.restarts):
                    rkey = (str(N), str(K), clab, str(T), str(r))
                    if rkey in done_runs:
                        continue
                    zero_init = r == 0  # restart 0 = deterministic zero (passive) init
                    seed = a.seed + 10_000 * T + r
                    ts = time.time()
                    F, epochs_run, steps_to_conv = optimize_once(state_fn, target, P, seed, zero_init, a, device)
                    el = time.time() - ts
                    append_csv(
                        runs_path,
                        dict(
                            N=N,
                            K=K,
                            C=C,
                            regime=regime,
                            coupling=clab,
                            gsh=gsh,
                            gin=gin,
                            T=T,
                            kappa_hard=kappa_hard,
                            restart=r,
                            seed=seed,
                            init=("zero" if r == 0 else "random"),
                            F=round(F, 8),
                            epochs_run=epochs_run,
                            steps_to_conv=steps_to_conv,
                            elapsed_s=round(el, 3),
                        ),
                        runs_fields,
                    )
                    done_runs.add(rkey)
                    Fs.append(F)
                    conv.append(steps_to_conv)
                    bar.update(1)
                    bar.set_postfix(sys=f"{N},{K}", g=clab, T=T, F=f"{F:.4f}")

                # ---- summary row for this (system,coupling,T): rebuild from ALL runs ----
                skey = (str(N), str(K), clab, str(T))
                if skey not in done_summ:
                    all_F = [
                        float(x["F"])
                        for x in read_rows(runs_path)
                        if (x["N"], x["K"], x["coupling"], x["T"]) == (str(N), str(K), clab, str(T))
                    ]
                    all_conv = [
                        int(x["steps_to_conv"])
                        for x in read_rows(runs_path)
                        if (x["N"], x["K"], x["coupling"], x["T"]) == (str(N), str(K), clab, str(T))
                    ]
                    if all_F:
                        arr = np.array(all_F)
                        cvv = np.array([c for c in all_conv if c >= 0])
                        row = dict(
                            N=N,
                            K=K,
                            C=C,
                            regime=regime,
                            coupling=clab,
                            gsh=gsh,
                            gin=gin,
                            T=T,
                            kappa_hard=kappa_hard,
                            n_restarts=len(all_F),
                            F_best=round(arr.max(), 6),
                            F_mean=round(arr.mean(), 6),
                            F_median=round(float(np.median(arr)), 6),
                            F_std=round(arr.std(), 6),
                            F_min=round(arr.min(), 6),
                            F_max=round(arr.max(), 6),
                            steps_to_conv_median=(int(np.median(cvv)) if cvv.size else -1),
                        )
                        for t in thresholds:
                            row[f"succ_{t:g}"] = round(float(np.mean(arr >= t)), 4)
                            row[f"reached_{t:g}"] = int(arr.max() >= t)
                        append_csv(summ_path, row, summ_fields)
                        done_summ.add(skey)
                        log.info(
                            "D(%d,%d) %s T=%d kh=%.3f F_best=%.4f mean=%.4f succ0.98=%.2f",
                            N,
                            K,
                            clab,
                            T,
                            kappa_hard,
                            arr.max(),
                            arr.mean(),
                            row.get("succ_0.98", float("nan")),
                        )
    bar.close()

    # ---- derived T_hat_min table (pure reduction of the summary; still data) ----
    summ = read_rows(summ_path)
    tmin_fields = ["N", "K", "C", "regime", "coupling", "gsh", "gin", "threshold", "T_hat_min", "kappa_hard_at_That"]
    Path(tmin_path).unlink(missing_ok=True)
    groups: dict[tuple, list[dict]] = {}
    for r in summ:
        groups.setdefault((r["N"], r["K"], r["coupling"]), []).append(r)
    for (Ns, Ks, clab), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda x: int(x["T"]))
        for t in thresholds:
            hit = next((x for x in rows if int(x[f"reached_{t:g}"]) == 1), None)
            append_csv(
                tmin_path,
                dict(
                    N=int(Ns),
                    K=int(Ks),
                    C=int(rows[0]["C"]),
                    regime=rows[0]["regime"],
                    coupling=clab,
                    gsh=rows[0]["gsh"],
                    gin=rows[0]["gin"],
                    threshold=t,
                    T_hat_min=(int(hit["T"]) if hit else -1),
                    kappa_hard_at_That=(float(hit["kappa_hard"]) if hit else float("nan")),
                ),
                tmin_fields,
            )

    log.info("ALL DONE. structural=%s reaching=%s summary=%s tmin=%s", struct_path, runs_path, summ_path, tmin_path)

    # ---- best-effort sanity plot (never breaks the data run) ----
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for reg, mk in [("generic", "o"), ("nearcomm", "s"), ("exactcomm", "x")]:
            pts = [(float(r["kappa_hard"]), float(r["F_best"])) for r in summ if r["regime"] == reg]
            if pts:
                pts.sort()
                ax[0].plot(*zip(*pts), mk, ls="none", ms=4, label=reg, alpha=0.7)
        ax[0].axhline(0.98, color="k", ls="--", lw=1)
        ax[0].set(xlabel=r"$\kappa_{hard}$", ylabel="F_best", title="reaching vs parameter-count (regime-split)")
        ax[0].legend()
        ax[0].grid(alpha=0.25)
        st = read_rows(struct_path)
        for reg, mk in [("generic", "o"), ("nearcomm", "s"), ("exactcomm", "x")]:
            pts = [(int(r["C"]), float(r["PR"])) for r in st if r["regime"] == reg and r["ensemble"] == "zero"]
            if pts:
                pts.sort()
                ax[1].plot(*zip(*pts), mk, ls="none", ms=4, label=reg, alpha=0.7)
        ax[1].set(xlabel="C", ylabel="PR_str (zero control)", title="structural PR by regime (A0)")
        ax[1].legend()
        ax[1].grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out / "sanity_overview.png", dpi=150)
        plt.close(fig)
        log.info("wrote sanity plot %s", out / "sanity_overview.png")
    except Exception as exc:
        log.warning("sanity plot skipped: %r", exc)


if __name__ == "__main__":
    main()
