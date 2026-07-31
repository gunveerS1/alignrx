"""
Print the real headline numbers for your resume and interview.

Run this AFTER `scripts/fetch_data.py`, so the figures come from real CMS data.
The script refuses to print resume numbers off synthetic data.

    python scripts/report_metrics.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import cms, features, model as model_mod, optimizer  # noqa: E402

BRAND, STATE = "Eliquis", "OH"


def main() -> None:
    logging.basicConfig(level=logging.WARNING)

    rows = cms.load_local(BRAND, STATE)
    is_real = rows is not None
    if not is_real:
        dev = Path(__file__).resolve().parent.parent / "data" / "dev_synthetic.json"
        if not dev.exists():
            print("No dataset found. Run: python scripts/fetch_data.py")
            return
        import json
        rows = json.loads(dev.read_text())
        print("=" * 68)
        print("  WARNING: SYNTHETIC DATA. These numbers are NOT resume-safe.")
        print("  Run `python scripts/fetch_data.py` first.")
        print("=" * 68)

    df = features.build(rows)
    potential = model_mod.PotentialModel().fit(df)
    scored = potential.score(df)

    coords = scored[["lat", "lon"]].to_numpy()
    weights = scored["calls_per_quarter"].to_numpy().astype(float)

    print()
    print("DATASET")
    print(f"  source                     {'REAL CMS API' if is_real else 'SYNTHETIC'}")
    print(f"  prescribers                {len(scored):,}")
    print(f"  cities                     {scored['city'].nunique():,}")
    print(f"  total claims               {int(scored['claims'].sum()):,}")
    print(f"  drug spend                 ${scored['drug_cost'].sum():,.0f}")
    print(f"  beneficiary counts hidden  {100 * scored['bene_suppressed'].mean():.1f}%")

    s1 = potential.metrics["stage1_panel_imputation"]
    s2 = potential.metrics["stage2_expected_volume"]
    rec = s1["censoring_recovery_test"]

    print()
    print("MODEL  (GroupKFold by city)")
    print(f"  stage 1 panel size    R2 {s1['r2']:.3f}   MAE {s1['mae']:.3f} (log)")
    print(f"  stage 2 expected vol  R2 {s2['r2']:.3f}   MAE {s2['mae']:.3f} (log)")
    if rec.get("status") == "ok":
        print(f"  censoring recovery test on {rec['n_holdout']:,} blinded rows:")
        print(f"    interval midpoint     MAE {rec['mae_midpoint_baseline']:.2f}")
        print(f"    naive extrapolation   MAE {rec['mae_naive_extrapolation']:.2f}")
        print(f"    censored EM           MAE {rec['mae_censored_em']:.2f}"
              f"  ({rec['censored_vs_naive_pct']:+.1f}% vs naive)")

    supp = scored[scored["bene_suppressed"]]
    print()
    print("SUPPRESSION IMPACT  (what dropping blank rows would cost)")
    print(f"  prescribers dropped        {len(supp):,} "
          f"({100 * len(supp) / len(scored):.1f}%)")
    print(f"  market potential lost      "
          f"{100 * supp['potential'].sum() / scored['potential'].sum():.1f}%")
    print(f"  A/A+ targets lost          "
          f"{int(supp['priority_tier'].isin(['A', 'A+']).sum()):,}")

    print()
    print("TERRITORY ALIGNMENT  vs equal-headcount geographic strips")
    print(f"  {'reps':>5} {'tol':>5} {'travel km':>10} {'vs base':>9} "
          f"{'CV':>7} {'vs base':>9} {'max/min':>8}")
    for k in (10, 15, 20, 25):
        base_labels = optimizer.baseline_geographic_strips(coords, k)
        base = optimizer.evaluate(coords, weights, base_labels, k)
        for tol in (0.05, 0.15):
            _, m, _ = optimizer.optimize(coords, weights, k, tolerance=tol)
            dt = 100 * (m.mean_travel_km - base.mean_travel_km) / base.mean_travel_km
            dc = 100 * (m.workload_cv - base.workload_cv) / max(base.workload_cv, 1e-9)
            print(f"  {k:>5} {tol:>5.0%} {m.mean_travel_km:>10.1f} {dt:>8.1f}% "
                  f"{m.workload_cv:>7.3f} {dc:>8.1f}% {m.max_min_ratio:>8.2f}")

    print()
    print("Use the best row above for your resume, and say which tolerance it")
    print("assumed. A number without its constraint is not a result.")
    if not is_real:
        print()
        print(">>> These came from SYNTHETIC data. Do not put them on a resume. <<<")


if __name__ == "__main__":
    main()
