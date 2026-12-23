"""
Cleaning, geocoding and feature engineering for CMS prescriber data.

The single most important thing happening in this file is how we handle CMS
*suppression*. To protect patient privacy CMS blanks out any beneficiary count
below 11. In the Ohio/Eliquis extract that affects about 41% of prescribers.

Dropping those rows would be the obvious move and it would be wrong: suppressed
prescribers are not missing at random, they are systematically the *small* ones.
Dropping them biases every downstream estimate upward and would hand the field
force a target list that is missing about 41% of prescribers.

We instead treat the beneficiary count as **left-censored at 11** and keep every
row. See model.py for how the censoring is carried into the estimator.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# CMS blanks any beneficiary count in 1..10.
SUPPRESSION_THRESHOLD = 11

# Specialties that actually matter for an oral anticoagulant field force.
# Everything else is folded into "Other" rather than one-hot exploded.
PRIORITY_SPECIALTIES = {
    "Cardiology",
    "Internal Medicine",
    "Family Practice",
    "Nurse Practitioner",
    "Physician Assistant",
    "Hospitalist",
    "Interventional Cardiology",
    "Cardiac Electrophysiology",
    "Geriatric Medicine",
    "Neurology",
    "Hematology-Oncology",
    "Nephrology",
    "Pulmonary Disease",
    "Vascular Surgery",
}

NUMERIC_COLS = [
    "Tot_Clms",
    "Tot_30day_Fills",
    "Tot_Day_Suply",
    "Tot_Drug_Cst",
    "Tot_Benes",
]


def _to_float(value: Any) -> float:
    """CMS ships everything as strings; blanks mean suppressed, not zero."""
    if value is None:
        return math.nan
    text = str(value).strip()
    if text == "" or text in {"#", "*"}:
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def clean(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Raw CMS records -> one tidy row per prescriber."""
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No CMS rows supplied")

    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = df[col].map(_to_float)

    df = df.rename(
        columns={
            "Prscrbr_NPI": "npi",
            "Prscrbr_Last_Org_Name": "last_name",
            "Prscrbr_First_Name": "first_name",
            "Prscrbr_City": "city",
            "Prscrbr_State_Abrvtn": "state",
            "Prscrbr_Type": "specialty",
            "Brnd_Name": "brand",
            "Tot_Clms": "claims",
            "Tot_30day_Fills": "fills_30day",
            "Tot_Day_Suply": "day_supply",
            "Tot_Drug_Cst": "drug_cost",
            "Tot_Benes": "beneficiaries",
        }
    )

    keep = [
        "npi", "last_name", "first_name", "city", "state", "specialty",
        "brand", "claims", "fills_30day", "day_supply", "drug_cost",
        "beneficiaries",
    ]
    df = df[[c for c in keep if c in df.columns]].copy()

    # A prescriber can appear once per brand; collapse to one row per NPI.
    df["city"] = df["city"].astype(str).str.strip().str.title()

    # min_count=1 matters: a plain .sum() over an all-NaN group returns 0.0,
    # which would silently convert "CMS suppressed this" into "zero patients"
    # and destroy the censoring signal the whole model depends on.
    def _nansum(series: pd.Series) -> float:
        return series.sum(min_count=1)

    df = (
        df.groupby("npi", as_index=False)
        .agg(
            last_name=("last_name", "first"),
            first_name=("first_name", "first"),
            city=("city", "first"),
            state=("state", "first"),
            specialty=("specialty", "first"),
            claims=("claims", _nansum),
            fills_30day=("fills_30day", _nansum),
            day_supply=("day_supply", _nansum),
            drug_cost=("drug_cost", _nansum),
            beneficiaries=("beneficiaries", _nansum),
        )
    )

    df = df[df["claims"].notna() & (df["claims"] > 0)].copy()

    # Censoring flag: True where CMS withheld the beneficiary count.
    df["bene_suppressed"] = df["beneficiaries"].isna()
    log.info(
        "%d prescribers, %.1f%% with suppressed beneficiary counts",
        len(df),
        100 * df["bene_suppressed"].mean(),
    )
    return df


def geocode(df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach lat/lon and city population using an offline gazetteer.

    Offline on purpose: no API key, no rate limit, and the result is
    deterministic, so a rerun of the pipeline reproduces the same territories.
    """
    import geonamescache

    gc = geonamescache.GeonamesCache()
    lookup: dict[tuple[str, str], dict[str, float]] = {}
    for rec in gc.get_cities().values():
        if rec.get("countrycode") != "US":
            continue
        key = (rec["name"].title(), rec.get("admin1code", ""))
        # Keep the largest match when city names repeat within a state.
        if key not in lookup or rec["population"] > lookup[key]["population"]:
            lookup[key] = {
                "lat": rec["latitude"],
                "lon": rec["longitude"],
                "population": rec["population"],
            }

    lat, lon, pop = [], [], []
    for city, state in zip(df["city"], df["state"]):
        hit = lookup.get((city, state))
        lat.append(hit["lat"] if hit else math.nan)
        lon.append(hit["lon"] if hit else math.nan)
        pop.append(hit["population"] if hit else math.nan)

    out = df.copy()
    out["lat"] = lat
    out["lon"] = lon
    out["city_population"] = pop

    matched = out["lat"].notna()
    log.info(
        "Geocoded %d/%d prescribers (%.1f%%)",
        matched.sum(), len(out), 100 * matched.mean(),
    )

    # Unmatched cities are small townships. Snap them to the state centroid of
    # matched points with jitter so they stay in the optimisation rather than
    # being silently dropped.
    if (~matched).any():
        rng = np.random.default_rng(7)
        clat, clon = out.loc[matched, "lat"].mean(), out.loc[matched, "lon"].mean()
        n_missing = int((~matched).sum())
        out.loc[~matched, "lat"] = clat + rng.normal(0, 0.35, n_missing)
        out.loc[~matched, "lon"] = clon + rng.normal(0, 0.45, n_missing)
        out.loc[~matched, "city_population"] = out["city_population"].median()
        out["geocode_exact"] = matched
    else:
        out["geocode_exact"] = True

    return out


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Derive the modelling features."""
    out = df.copy()

    # Intensity ratios: how each script behaves, independent of volume.
    out["days_per_claim"] = out["day_supply"] / out["claims"].clip(lower=1)
    out["cost_per_claim"] = out["drug_cost"] / out["claims"].clip(lower=1)
    out["cost_per_day"] = out["drug_cost"] / out["day_supply"].clip(lower=1)
    out["fills_per_claim"] = out["fills_30day"] / out["claims"].clip(lower=1)

    # Chronic-therapy signal: anticoagulants are maintenance drugs, so a high
    # day-supply-per-claim means an established, adherent patient panel.
    out["chronic_index"] = (out["days_per_claim"] / 30.0).clip(0, 6)

    out["specialty_grouped"] = np.where(
        out["specialty"].isin(PRIORITY_SPECIALTIES), out["specialty"], "Other"
    )
    out["is_specialist"] = out["specialty"].str.contains(
        "Cardio|Electrophys|Neurolog|Hematol|Nephrol|Vascular", case=False, na=False
    ).astype(int)
    out["is_midlevel"] = out["specialty"].isin(
        ["Nurse Practitioner", "Physician Assistant"]
    ).astype(int)

    out["log_city_population"] = np.log1p(out["city_population"].fillna(0))
    out["is_metro"] = (out["city_population"].fillna(0) > 100_000).astype(int)

    # Local competition: how many other prescribers share this city.
    city_counts = out.groupby("city")["npi"].transform("count")
    out["city_prescriber_count"] = city_counts
    out["log_city_prescriber_count"] = np.log1p(city_counts)

    # Share of the city's volume this prescriber holds - a decent proxy for
    # local influence and a genuinely predictive feature.
    city_claims = out.groupby("city")["claims"].transform("sum")
    out["city_claim_share"] = out["claims"] / city_claims.clip(lower=1)

    return out


FEATURE_COLUMNS = [
    "days_per_claim",
    "cost_per_claim",
    "cost_per_day",
    "fills_per_claim",
    "chronic_index",
    "is_specialist",
    "is_midlevel",
    "log_city_population",
    "is_metro",
    "log_city_prescriber_count",
    "city_claim_share",
]


def build(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Full pipeline: raw CMS records -> model-ready frame."""
    return engineer(geocode(clean(rows)))
