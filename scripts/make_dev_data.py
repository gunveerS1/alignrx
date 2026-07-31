"""
Generate a SYNTHETIC development dataset in the exact CMS response schema.

Why this exists
---------------
The real pipeline runs on live CMS data (`scripts/fetch_data.py`). This module
exists so the test suite and a first-time contributor can run the whole stack
with no network access, and so CI is deterministic.

It is NOT a substitute for the real data and nothing produced here should ever
be quoted as a result. Every distribution below is calibrated against a real
25-row CMS sample (`data/sample_real_cms.json`, genuine API output) so the
synthetic frame exercises the same code paths - including CMS suppression,
which is the part of the pipeline most likely to break.

Usage:
    python scripts/make_dev_data.py --n 4000 --out data/dev_synthetic.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# Ohio cities with real populations, used to place synthetic prescribers in
# plausible geography. Populations drive the sampling weights.
OHIO_CITIES = [
    ("Columbus", 913175), ("Cleveland", 365379), ("Cincinnati", 311097),
    ("Toledo", 265638), ("Akron", 197542), ("Dayton", 135512),
    ("Parma", 79937), ("Canton", 71885), ("Youngstown", 64312),
    ("Lorain", 63730), ("Hamilton", 62592), ("Springfield", 58662),
    ("Kettering", 55175), ("Elyria", 53757), ("Lakewood", 50376),
    ("Cuyahoga Falls", 49206), ("Middletown", 48694), ("Euclid", 47164),
    ("Newark", 47573), ("Mansfield", 46454), ("Mentor", 46979),
    ("Beavercreek", 46549), ("Cleveland Heights", 44011), ("Strongsville", 44750),
    ("Dublin", 47824), ("Fairfield", 42510), ("Findlay", 41202),
    ("Warren", 39201), ("Lancaster", 40552), ("Lima", 38771),
    ("Huber Heights", 38101), ("Westerville", 39190), ("Marion", 36837),
    ("Grove City", 41252), ("Reynoldsburg", 39017), ("Delaware", 41302),
    ("Brunswick", 34255), ("Upper Arlington", 35366), ("Stow", 34837),
    ("North Olmsted", 31359), ("Gahanna", 35726), ("Westlake", 34228),
    ("North Royalton", 30444), ("Massillon", 32636), ("Barberton", 26550),
    ("Wooster", 27232), ("Zanesville", 25487), ("Sandusky", 25793),
    ("Ashtabula", 17971), ("Coshocton", 11216), ("Hillsboro", 6605),
    ("Troy", 26305), ("Perrysburg", 25041), ("Wadsworth", 24065),
    ("Blacklick", 12000), ("Toronto", 5091),
]

# Specialty mix observed in the real Eliquis / Ohio extract.
SPECIALTIES = [
    ("Nurse Practitioner", 0.30), ("Internal Medicine", 0.20),
    ("Family Practice", 0.18), ("Cardiology", 0.10),
    ("Physician Assistant", 0.08), ("Hospitalist", 0.05),
    ("Interventional Cardiology", 0.03), ("Geriatric Medicine", 0.02),
    ("Nephrology", 0.02), ("Neurology", 0.02),
]

# Calibrated from the real sample: Eliquis runs ~$19.1 per day of supply.
COST_PER_DAY_MEAN = 19.1
COST_PER_DAY_SD = 0.9

SUPPRESSION_THRESHOLD = 11

LAST_NAMES = [
    "Swartz", "Asimeng", "Mclemore", "Sterner", "Mayor", "Stickney", "Purdy",
    "Monahan", "Owen", "Boateng", "Vijayam", "Anderson", "Bruskotter",
    "Skomski", "Schaler", "Adkins", "Chaudhry", "Ashley", "Perrine", "Dupee",
    "Woodard", "Roberts", "Marable", "Howell", "Nameth", "Whitfield", "Okoro",
    "Lindqvist", "Batra", "Delacruz", "Fenwick", "Ramaswamy",
]
FIRST_NAMES = [
    "Benjamin", "Andrea", "Scott", "Ariel", "Kelsey", "Graham", "Alicia",
    "Martin", "Samuel", "Naveen", "Connor", "Kara", "Heather", "Kiersten",
    "Tashia", "Hasan", "Jennie", "Jamie", "Jacquelyn", "Nicholas", "Geoffrey",
    "Kathleen", "Dawn", "Shana", "Priya", "Marcus", "Elena", "Tobias",
]


def generate(n: int, seed: int = 42) -> list[dict[str, str]]:
    rng = np.random.default_rng(seed)

    city_names = [c for c, _ in OHIO_CITIES]
    city_pops = np.array([p for _, p in OHIO_CITIES], dtype=float)
    city_probs = city_pops / city_pops.sum()

    spec_names = [s for s, _ in SPECIALTIES]
    spec_probs = np.array([p for _, p in SPECIALTIES])
    spec_probs = spec_probs / spec_probs.sum()

    rows: list[dict[str, str]] = []
    for i in range(n):
        city = city_names[rng.choice(len(city_names), p=city_probs)]
        specialty = spec_names[rng.choice(len(spec_names), p=spec_probs)]

        # Volume is lognormal and specialty-shifted: cardiologists write more
        # anticoagulant volume than family practice.
        spec_shift = {
            "Cardiology": 0.85, "Interventional Cardiology": 0.75,
            "Nephrology": 0.25, "Neurology": 0.15, "Geriatric Medicine": 0.35,
            "Hospitalist": -0.25, "Physician Assistant": -0.15,
        }.get(specialty, 0.0)
        claims = float(np.expm1(rng.normal(3.35 + spec_shift, 0.95)))
        claims = float(np.clip(round(claims), 11, 3000))

        # Chronic maintenance therapy: 30-70 days of supply per claim.
        days_per_claim = float(np.clip(rng.normal(42, 11), 20, 95))
        day_supply = round(claims * days_per_claim)

        cost_per_day = float(np.clip(rng.normal(COST_PER_DAY_MEAN, COST_PER_DAY_SD), 12, 28))
        drug_cost = round(day_supply * cost_per_day, 2)

        fills = round(claims * float(np.clip(rng.normal(1.5, 0.45), 0.9, 3.2)), 1)

        # Panel size: claims per beneficiary clusters around 3-6 for a
        # maintenance drug, with noise.
        claims_per_bene = float(np.clip(rng.normal(4.4, 1.5), 1.2, 14))
        benes = max(1, round(claims / claims_per_bene))

        # CMS suppression: any count below 11 is blanked.
        suppressed = benes < SUPPRESSION_THRESHOLD
        bene_field = "" if suppressed else str(benes)

        rows.append(
            {
                "Prscrbr_NPI": str(1_000_000_000 + i * 7 + int(rng.integers(0, 7))),
                "Prscrbr_Last_Org_Name": LAST_NAMES[rng.integers(len(LAST_NAMES))],
                "Prscrbr_First_Name": FIRST_NAMES[rng.integers(len(FIRST_NAMES))],
                "Prscrbr_City": city,
                "Prscrbr_State_Abrvtn": "OH",
                "Prscrbr_State_FIPS": "39",
                "Prscrbr_Type": specialty,
                "Prscrbr_Type_Src": "Claim-Specialty",
                "Brnd_Name": "Eliquis",
                "Gnrc_Name": "Apixaban",
                "Tot_Clms": str(int(claims)),
                "Tot_30day_Fills": str(fills),
                "Tot_Day_Suply": str(int(day_supply)),
                "Tot_Drug_Cst": str(drug_cost),
                "Tot_Benes": bene_field,
                "GE65_Sprsn_Flag": "#" if suppressed else "",
                "GE65_Tot_Clms": "" if suppressed else str(int(claims * 0.9)),
                "GE65_Tot_30day_Fills": "",
                "GE65_Tot_Drug_Cst": "",
                "GE65_Tot_Day_Suply": "",
                "GE65_Bene_Sprsn_Flag": "*" if suppressed else "",
                "GE65_Tot_Benes": "",
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "data" / "dev_synthetic.json"))
    args = ap.parse_args()

    rows = generate(args.n, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows))

    suppressed = sum(1 for r in rows if r["Tot_Benes"] == "")
    print(f"Wrote {len(rows)} SYNTHETIC rows to {out}")
    print(f"  suppressed beneficiary counts: {suppressed} ({100*suppressed/len(rows):.1f}%)")
    print("  NOTE: synthetic data. Never quote results from this file.")


if __name__ == "__main__":
    main()
