#!/usr/bin/env python3
"""Phase B.1: threshold-free reanalysis of the generic reaching campaign.

Reads the recovered Campaign R1 reaching summaries and derives, for every
(system, coupling) reaching curve:

  * the monotone best-fidelity envelope F_best(kappa_hard);
  * the derived hitting budget kappa_hard^(F) at F in {.95,.98,.99,.999}
    (first horizon whose envelope reaches F);
  * the high-fidelity infidelity view eta = 1 - F_best.

It then aggregates kappa_hard^(F) across the generic curves (median/IQR/range)
as a function of F, so that F=0.98 is only one sampled point with no privileged
status.

No new optimization is performed. Only recovered raw rows are used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FIDELITIES = [0.95, 0.98, 0.99, 0.999]
GROUP = ["N", "K", "C", "regime", "coupling", "gsh", "gin"]


def load_summary(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["T"] = pd.to_numeric(df["T"], errors="coerce")
    df = df[df["T"].notna()].copy()
    df["T"] = df["T"].astype(int)
    for col in ["kappa_hard", "F_best"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def hitting_budget(sub: pd.DataFrame, fidelity: float) -> dict:
    """First horizon whose *monotone envelope* of F_best reaches `fidelity`."""
    sub = sub.sort_values("T")
    env = np.maximum.accumulate(sub["F_best"].to_numpy())
    mask = env >= fidelity
    if not mask.any():
        return {"reached": False, "T_hit": None, "kappa_hard_hit": None}
    idx = int(np.argmax(mask))
    row = sub.iloc[idx]
    return {
        "reached": True,
        "T_hit": int(row["T"]),
        "kappa_hard_hit": float(row["kappa_hard"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=Path.cwd())
    ap.add_argument("--out-dir", type=Path, default=Path("results/generic_analysis"))
    args = ap.parse_args()
    repo = args.repo.resolve()
    out_dir = (repo / args.out_dir) if not args.out_dir.is_absolute() else args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for tag in ["campaign_r1", "campaign_r1_largeC"]:
        p = repo / "results/reaching_archives" / tag / "reaching_summary.csv"
        df = load_summary(p)
        df["campaign"] = tag
        frames.append(df)
    alldf = pd.concat(frames, ignore_index=True)

    # Per-curve hitting budgets + full envelope trace export.
    per_curve_rows = []
    envelope_rows = []
    for key, sub in alldf.groupby(GROUP + ["campaign"], dropna=False):
        sub = sub.sort_values("T")
        env = np.maximum.accumulate(sub["F_best"].to_numpy())
        for (_, r), e in zip(sub.iterrows(), env):
            envelope_rows.append(
                {
                    **{g: r[g] for g in GROUP},
                    "campaign": r["campaign"],
                    "T": int(r["T"]),
                    "kappa_hard": float(r["kappa_hard"]),
                    "F_best": float(r["F_best"]),
                    "F_best_envelope": float(e),
                    "eta_best_envelope": float(1.0 - e),
                }
            )
        rec = {g: (key[GROUP.index(g)] if g in GROUP else None) for g in GROUP}
        rec["campaign"] = sub["campaign"].iloc[0]
        rec["F_best_max"] = float(sub["F_best"].max())
        for F in FIDELITIES:
            h = hitting_budget(sub, F)
            rec[f"kappa_hard_at_F{F}"] = h["kappa_hard_hit"]
            rec[f"T_hit_at_F{F}"] = h["T_hit"]
        per_curve_rows.append(rec)

    per_curve = pd.DataFrame(per_curve_rows)
    envelope = pd.DataFrame(envelope_rows)
    per_curve.to_csv(out_dir / "per_curve_hitting_budget.csv", index=False)
    envelope.to_csv(out_dir / "envelope_traces.csv", index=False)

    # Aggregate over GENERIC curves only (the collapse claim is about generics).
    generic = per_curve[per_curve["regime"] == "generic"]
    agg = {"n_generic_curves": int(len(generic)), "fidelity_levels": {}}
    for F in FIDELITIES:
        col = generic[f"kappa_hard_at_F{F}"].dropna()
        agg["fidelity_levels"][str(F)] = {
            "eta": round(1.0 - F, 6),
            "n_curves_reached": int(len(col)),
            "kappa_hard_median": float(col.median()) if len(col) else None,
            "kappa_hard_iqr": float(col.quantile(0.75) - col.quantile(0.25)) if len(col) else None,
            "kappa_hard_min": float(col.min()) if len(col) else None,
            "kappa_hard_max": float(col.max()) if len(col) else None,
        }
    (out_dir / "generic_budget_vs_fidelity.json").write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {out_dir}")
    print(f"generic curves: {agg['n_generic_curves']}")
    for F in FIDELITIES:
        s = agg["fidelity_levels"][str(F)]
        print(
            f"  F={F} (eta={s['eta']}): n={s['n_curves_reached']} "
            f"kappa_hard median={s['kappa_hard_median']} "
            f"range=[{s['kappa_hard_min']},{s['kappa_hard_max']}]"
        )


if __name__ == "__main__":
    main()
