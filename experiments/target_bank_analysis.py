#!/usr/bin/env python3
"""Phase C analysis: merged 16/class paired target selectivity.

Combines the historical old-target full curves (indices 0..7, from the recovered
publication archive) with the V4 appended full curves (indices 8..15, from
target_extension.py) into a single 16/class paired analysis of

    Delta T(F) = T_hit_nearcomm(F) - T_hit_generic(F)

at each supported fidelity, per (system, class). Reports every pair, median/IQR,
near-comm-faster fraction, and an exact two-sided sign test. The Dicke benchmark
is reported separately as a deterministic reference.

Provenance guard: every appended target's SHA-256 in the appended curves must
match the committed bank manifest before it is merged. Old-target hashes were
already verified byte-identical in Phase A.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FIDELITIES = [0.95, 0.98, 0.99, 0.999]
RANDOM_CLASSES = ["phase_uniform", "random_sign", "random_positive", "haar"]
FVAL = "fidelity_observed_optimizer_dependent"


def envelope_thit(sub: pd.DataFrame, F: float):
    g = sub.groupby("T_evaluated")[FVAL].max().sort_index()
    env = np.maximum.accumulate(g.to_numpy())
    mask = env >= F
    if not mask.any():
        return None
    return int(g.index.to_numpy()[int(np.argmax(mask))])


def sign_test_two_sided(diffs: np.ndarray) -> float:
    """Exact two-sided sign test p-value (zeros dropped)."""
    nz = diffs[diffs != 0]
    n = len(nz)
    if n == 0:
        return 1.0
    k = int((nz > 0).sum())
    from math import comb

    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / (2**n)
    return float(min(1.0, 2.0 * tail))


def load_appended(path: Path, bank_manifest: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df[FVAL] = pd.to_numeric(df[FVAL], errors="coerce")
    man = json.loads(bank_manifest.read_text())
    want = {(r["target_class"], int(r["target_index"])): r["sha256"] for r in man["targets"]}
    for (cls, idx), g in df.groupby(["target_class", "target_index"]):
        got = set(g["target_sha256"].unique())
        exp = want.get((cls, int(idx)))
        if exp is None or got != {exp}:
            raise ValueError(f"appended hash mismatch {cls} {idx}: {got} vs {exp}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=Path.cwd())
    ap.add_argument("--out-dir", type=Path, default=Path("results/target_bank_analysis"))
    args = ap.parse_args()
    repo = args.repo.resolve()
    out_dir = (repo / args.out_dir) if not args.out_dir.is_absolute() else args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    old = pd.read_csv(repo / "results/target_curves/checkpoints/curves.csv")
    old[FVAL] = pd.to_numeric(old[FVAL], errors="coerce")

    systems = {(9, 4): "bank_N9_K4", (10, 5): "bank_N10_K5"}
    append_root = repo / "results/target_extension"

    per_target = []
    summary = {"fidelities": FIDELITIES, "systems": {}, "status": {}}
    for (N, K), bank in systems.items():
        old_sys = old[(old.N == N) & (old.K == K)]
        app_path = append_root / f"D{N}K{K}" / "checkpoints" / "curves.csv"
        if not app_path.exists():
            summary["status"][f"D({N},{K})"] = "appended curves not yet available"
            continue
        app = load_appended(app_path, repo / f"results/target_banks/{bank}.manifest.json")
        merged = pd.concat([old_sys, app], ignore_index=True)

        rows = []
        for (cls, idx), g in merged.groupby(["target_class", "target_index"]):
            rec = {"N": N, "K": K, "target_class": cls, "target_index": int(idx)}
            for coup in ["generic", "nearcomm"]:
                gc = g[g["coupling"] == coup]
                for F in FIDELITIES:
                    rec[f"Thit_{coup}_F{F}"] = envelope_thit(gc, F)
            for F in FIDELITIES:
                tn, tg = rec[f"Thit_nearcomm_F{F}"], rec[f"Thit_generic_F{F}"]
                rec[f"dT_F{F}"] = (tn - tg) if (tn is not None and tg is not None) else None
            rows.append(rec)
            per_target.append(rec)
        ptc = pd.DataFrame(rows)

        sysrec = {}
        for cls in RANDOM_CLASSES:
            gc = ptc[ptc.target_class == cls]
            n_idx = int(gc.target_index.nunique())
            clsrec = {"n_targets": n_idx}
            for F in FIDELITIES:
                d = gc[f"dT_F{F}"].dropna().to_numpy().astype(float)
                if len(d) == 0:
                    clsrec[str(F)] = {"n_pairs": 0}
                    continue
                clsrec[str(F)] = {
                    "n_pairs": int(len(d)),
                    "dT_median": float(np.median(d)),
                    "dT_iqr": float(np.quantile(d, 0.75) - np.quantile(d, 0.25)),
                    "n_nearcomm_faster": int((d < 0).sum()),
                    "n_generic_faster": int((d > 0).sum()),
                    "frac_nearcomm_faster": round(float((d < 0).mean()), 4),
                    "sign_test_p": round(sign_test_two_sided(d), 5),
                }
            sysrec[cls] = clsrec
        dk = ptc[ptc.target_class == "dicke"]
        if len(dk):
            sysrec["dicke_benchmark"] = {
                str(F): {
                    "Thit_generic": (
                        None if pd.isna(dk[f"Thit_generic_F{F}"].iloc[0]) else int(dk[f"Thit_generic_F{F}"].iloc[0])
                    ),
                    "Thit_nearcomm": (
                        None if pd.isna(dk[f"Thit_nearcomm_F{F}"].iloc[0]) else int(dk[f"Thit_nearcomm_F{F}"].iloc[0])
                    ),
                }
                for F in FIDELITIES
            }
        summary["systems"][f"D({N},{K})"] = sysrec
        summary["status"][f"D({N},{K})"] = f"merged 16/class ({len(ptc)} targets incl dicke)"

    pd.DataFrame(per_target).to_csv(out_dir / "merged_16class_per_target.csv", index=False)
    (out_dir / "merged_16class_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out_dir}")
    for sysname, st in summary["status"].items():
        print(f"== {sysname}: {st} ==")
        rec = summary["systems"].get(sysname, {})
        for cls in RANDOM_CLASSES:
            if cls in rec:
                parts = []
                for F in FIDELITIES:
                    s = rec[cls].get(str(F), {})
                    if s.get("n_pairs"):
                        parts.append(
                            f"F{F}: med dT={s['dT_median']:+.1f} nc-fast {s['n_nearcomm_faster']}/{s['n_pairs']} p={s['sign_test_p']}"
                        )
                print(f"  {cls:16s} n={rec[cls]['n_targets']} | " + " | ".join(parts))


if __name__ == "__main__":
    main()
