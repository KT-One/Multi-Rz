#!/usr/bin/env python3
"""Phase B.2: threshold-free reanalysis of the historical Fig. 6 target curves.

Recomputes, from the recovered full integer-horizon publication curves (old
target indices 0..7 only), the paired near-commensurate vs generic hitting-time
difference

    Delta T(F) = T_hit_nearcomm(F) - T_hit_generic(F)

at each supported fidelity F in {.95,.98,.99,.999}, per (system, class, index).
This re-expresses the old Fig. 6 selectivity result over the full fidelity range
rather than only at the retired F=0.98 anchor. No new optimization is run.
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


def best_envelope(sub: pd.DataFrame) -> pd.DataFrame:
    """Best over restarts per horizon, then monotone (cummax) envelope."""
    g = sub.groupby("T_evaluated")[FVAL].max().sort_index()
    env = np.maximum.accumulate(g.to_numpy())
    return pd.DataFrame({"T": g.index.to_numpy(), "F_best": g.to_numpy(), "F_env": env})


def t_hit(curve: pd.DataFrame, F: float):
    mask = curve["F_env"].to_numpy() >= F
    if not mask.any():
        return None
    return int(curve["T"].to_numpy()[int(np.argmax(mask))])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=Path.cwd())
    ap.add_argument("--out-dir", type=Path, default=Path("results/target_analysis"))
    args = ap.parse_args()
    repo = args.repo.resolve()
    out_dir = (repo / args.out_dir) if not args.out_dir.is_absolute() else args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    src = repo / "results/target_curves/checkpoints/curves.csv"
    df = pd.read_csv(src)
    df[FVAL] = pd.to_numeric(df[FVAL], errors="coerce")

    # Per (system, class, index, coupling): hitting time at each F.
    per_target = []
    for (N, K, C, cls, idx), g in df.groupby(["N", "K", "C", "target_class", "target_index"]):
        rec = {"N": N, "K": K, "C": C, "target_class": cls, "target_index": int(idx)}
        for coup in ["generic", "nearcomm"]:
            cur = best_envelope(g[g["coupling"] == coup])
            rec[f"Fmax_{coup}"] = float(cur["F_env"].max())
            for F in FIDELITIES:
                rec[f"Thit_{coup}_F{F}"] = t_hit(cur, F)
        for F in FIDELITIES:
            tn, tg = rec[f"Thit_nearcomm_F{F}"], rec[f"Thit_generic_F{F}"]
            rec[f"dT_F{F}"] = (tn - tg) if (tn is not None and tg is not None) else None
        per_target.append(rec)

    pt = pd.DataFrame(per_target)
    pt.to_csv(out_dir / "per_target_hitting.csv", index=False)

    # Paired statistics per (system, random class) over indices 0..7.
    summary = {"fidelities": FIDELITIES, "systems": {}}
    for (N, K), gs in pt[pt["target_class"].isin(RANDOM_CLASSES)].groupby(["N", "K"]):
        sysrec = {}
        for cls, gc in gs.groupby("target_class"):
            clsrec = {}
            for F in FIDELITIES:
                d = gc[f"dT_F{F}"].dropna().to_numpy()
                n = len(d)
                if n == 0:
                    clsrec[str(F)] = {"n_pairs": 0}
                    continue
                n_neg = int((d < 0).sum())  # near-comm faster => dT<0
                n_pos = int((d > 0).sum())
                clsrec[str(F)] = {
                    "n_pairs": n,
                    "dT_median": float(np.median(d)),
                    "dT_iqr": float(np.quantile(d, 0.75) - np.quantile(d, 0.25)),
                    "frac_nearcomm_faster": round(n_neg / n, 4),
                    "n_nearcomm_faster": n_neg,
                    "n_generic_faster": n_pos,
                }
            sysrec[cls] = clsrec
        # Dicke deterministic benchmark (single target, kept separate).
        dk = pt[(pt.N == N) & (pt.K == K) & (pt.target_class == "dicke")]
        if len(dk):

            def _int_or_none(v):
                return None if pd.isna(v) else int(v)

            sysrec["dicke_benchmark"] = {
                str(F): {
                    "Thit_generic": _int_or_none(dk[f"Thit_generic_F{F}"].iloc[0]),
                    "Thit_nearcomm": _int_or_none(dk[f"Thit_nearcomm_F{F}"].iloc[0]),
                }
                for F in FIDELITIES
            }
        summary["systems"][f"D({N},{K})"] = sysrec

    (out_dir / "paired_selectivity_vs_fidelity.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {out_dir}")
    for sysname, sysrec in summary["systems"].items():
        print(f"== {sysname} ==")
        for cls in RANDOM_CLASSES:
            row = []
            for F in FIDELITIES:
                s = sysrec[cls][str(F)]
                if s.get("n_pairs"):
                    row.append(
                        f"F{F}: median dT={s['dT_median']:+.1f} ({s['n_nearcomm_faster']}/{s['n_pairs']} nc-faster)"
                    )
                else:
                    row.append(f"F{F}: n=0")
            print(f"  {cls:16s} " + " | ".join(row))


if __name__ == "__main__":
    main()
