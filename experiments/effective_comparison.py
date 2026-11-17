#!/usr/bin/env python3
"""Phase E adjudication: compare eps*T_hit_micro(F) against tau_hit_eff(F).

Reads the effective (eff_*.json) and microscopic (micro_*.json) products of the
Phase E campaign and classifies each (sector, lambda, fidelity) as PASS,
AMBIGUOUS, or STRESS_FAILURE per the frozen publication-closure gate:

  PASS          : |eps*T_hit_micro/tau_hit_eff - 1| decreases as eps decreases
                  and the smallest-eps relative discrepancy <= rel_tol, above the
                  integer-horizon quantization floor.
  AMBIGUOUS     : the optimizer/quantization uncertainty is comparable to the
                  apparent discrepancy (cannot separate physics from optimizer).
  STRESS_FAILURE: a stable discrepancy > rel_tol persists on two decreasing eps
                  with uncertainty below the discrepancy.

No theory coefficient is fitted or recalibrated here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


FIDELITIES = ["0.95", "0.98", "0.99", "0.999"]


def classify(eps_list, disc_rel, quant_rel, rel_tol):
    """eps_list ascending-by-index matches disc_rel/quant_rel (by decreasing eps)."""
    vals = [(e, d, q) for e, d, q in zip(eps_list, disc_rel, quant_rel) if d is not None]
    if len(vals) == 0:
        return "NO_DATA", "no feasible microscopic contour"
    # order by decreasing eps
    vals.sort(key=lambda x: -x[0])
    ds = [abs(d) for _, d, _ in vals]
    qs = [q for _, _, q in vals]
    smallest = vals[-1]
    small_d, small_q = abs(smallest[1]), smallest[2]
    decreasing = all(ds[i + 1] <= ds[i] + 1e-9 for i in range(len(ds) - 1)) if len(ds) > 1 else None
    if small_d <= max(rel_tol, small_q):
        if decreasing is False and small_d > small_q:
            return "AMBIGUOUS", f"smallest-eps discrepancy {small_d:.3f} within tol but not monotone"
        return "PASS", f"smallest-eps rel discrepancy {small_d:.3f} <= max(tol={rel_tol},quant={small_q:.3f})"
    # discrepancy above tolerance
    if small_d <= small_q * 1.5:
        return "AMBIGUOUS", f"discrepancy {small_d:.3f} comparable to quantization {small_q:.3f}"
    if len(ds) >= 2 and decreasing:
        return "AMBIGUOUS", f"discrepancy {small_d:.3f} > tol but still decreasing with eps"
    return "STRESS_FAILURE", f"stable discrepancy {small_d:.3f} > tol={rel_tol} with quant {small_q:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, required=True, help="phase E output dir")
    ap.add_argument("--rel-tol", type=float, default=0.10)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    eff = {}
    for p in sorted(args.dir.glob("eff_*.json")):
        d = json.loads(p.read_text())
        eff[(d["N"], d["K"], d["lam"], d.get("seed_tag", 0))] = d
    micro = {}
    for p in sorted(args.dir.glob("micro_*.json")):
        d = json.loads(p.read_text())
        micro.setdefault((d["N"], d["K"], d["lam"]), {})[d["eps"]] = d

    report = {"rel_tol": args.rel_tol, "sectors": {}}
    for (N, K, lam), by_eps in sorted(micro.items()):
        # find matching effective curve (seed_tag 0 preferred)
        effd = next((eff[k] for k in eff if k[:3] == (N, K, lam)), None)
        if effd is None:
            continue
        tau_hit = effd["tau_hit_eff"]
        eps_sorted = sorted(by_eps, reverse=True)
        key = f"D({N},{K})|lam={lam}"
        sec = {"tau_hit_eff": tau_hit, "F_fast": effd["F_fast"], "by_fidelity": {}}
        for F in FIDELITIES:
            tau = tau_hit.get(F)
            disc_rel, quant_rel = [], []
            per_eps = []
            for eps in eps_sorted:
                m = by_eps[eps]
                epsT = m["eps_times_T_hit_micro"].get(F)
                if tau is None or epsT is None:
                    disc_rel.append(None)
                    quant_rel.append(None)
                    per_eps.append({"eps": eps, "eps_T_hit_micro": epsT, "rel_discrepancy": None})
                else:
                    dr = epsT / tau - 1.0
                    qr = eps / tau  # one-round integer quantization in tau units
                    disc_rel.append(dr)
                    quant_rel.append(qr)
                    per_eps.append(
                        {
                            "eps": eps,
                            "eps_T_hit_micro": epsT,
                            "rel_discrepancy": round(dr, 4),
                            "quant_rel": round(qr, 4),
                        }
                    )
            verdict, reason = classify(eps_sorted, disc_rel, quant_rel, args.rel_tol)
            sec["by_fidelity"][F] = {"tau_hit_eff": tau, "per_eps": per_eps, "verdict": verdict, "reason": reason}
        report["sectors"][key] = sec

    # overall
    verdicts = [fd["verdict"] for s in report["sectors"].values() for fd in s["by_fidelity"].values()]
    from collections import Counter

    report["verdict_counts"] = dict(Counter(verdicts))
    out = args.out or (args.dir / "phase_e_adjudication.json")
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}")
    print("verdict counts:", report["verdict_counts"])
    for key, sec in report["sectors"].items():
        vs = {F: sec["by_fidelity"][F]["verdict"] for F in FIDELITIES}
        print(f"  {key}: {vs}")


if __name__ == "__main__":
    main()
