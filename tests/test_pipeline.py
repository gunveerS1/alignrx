"""
Tests for the AlignRx pipeline.

The suite deliberately leans on the properties that would quietly ruin the
analysis if they broke - CMS suppression being read as zero, workload caps
being violated, cities leaking across validation folds - rather than on
snapshot assertions that only prove the code still runs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend import features, model, optimizer  # noqa: E402
from scripts.make_dev_data import generate  # noqa: E402


@pytest.fixture(scope="module")
def raw_rows():
    return generate(900, seed=7)


@pytest.fixture(scope="module")
def frame(raw_rows):
    return features.build(raw_rows)


@pytest.fixture(scope="module")
def scored(frame):
    return model.PotentialModel().fit(frame).score(frame)


# --- data integrity -------------------------------------------------------

def test_real_cms_sample_parses():
    """The committed fixture is genuine API output; parsing must not regress."""
    sample = ROOT / "data" / "sample_real_cms.json"
    if not sample.exists():
        pytest.skip("real CMS sample not present")
    rows = json.loads(sample.read_text())
    df = features.clean(rows)
    assert len(df) > 0
    assert df["claims"].gt(0).all()


def test_suppressed_beneficiaries_stay_nan(raw_rows):
    """
    The single most dangerous bug in this pipeline.

    A plain groupby().sum() turns an all-NaN group into 0.0, which silently
    reclassifies "CMS withheld this count" as "this prescriber has no
    patients". Every downstream estimate would then be wrong in the same
    direction, and nothing would crash.
    """
    df = features.clean(raw_rows)
    assert df["bene_suppressed"].sum() > 0, "fixture should contain suppressed rows"
    assert df.loc[df["bene_suppressed"], "beneficiaries"].isna().all()
    assert not (df.loc[df["bene_suppressed"], "beneficiaries"] == 0).any()


def test_suppression_rate_is_realistic(frame):
    """Broad sanity bounds; the real Ohio/Eliquis extract is 41.3% suppressed."""
    assert 0.4 < frame["bene_suppressed"].mean() < 0.8


def test_geocoding_covers_everyone(frame):
    assert frame["lat"].notna().all()
    assert frame["lon"].notna().all()
    # Ohio bounding box, generously drawn.
    assert frame["lat"].between(37.5, 43.0).all()
    assert frame["lon"].between(-86.0, -79.5).all()


def test_no_feature_is_all_nan(frame):
    for col in features.FEATURE_COLUMNS:
        assert frame[col].notna().any(), f"{col} is entirely NaN"


# --- model ----------------------------------------------------------------

def test_imputed_panels_respect_censoring_interval(scored):
    """A suppressed count is known to be 1-10. Predictions must land there."""
    supp = scored[scored["bene_suppressed"]]
    assert supp["panel"].between(1, model.SUPPRESSION_THRESHOLD - 1).all()


def test_observed_panels_are_untouched(scored):
    obs = scored[~scored["bene_suppressed"]]
    assert np.allclose(obs["panel"], obs["beneficiaries"])


def test_model_beats_the_mean(frame):
    """A negative R² would mean the model is worse than predicting the mean."""
    m = model.PotentialModel().fit(frame)
    assert m.metrics["stage2_expected_volume"]["r2"] > 0.2
    assert m.metrics["stage1_panel_imputation"]["r2"] > 0.2


def test_censored_em_beats_naive_extrapolation(frame):
    """
    The justification for the EM fit. Training only on visible rows and
    clipping into the censored interval is the obvious approach; it should
    lose to treating the censored values as latent.
    """
    m = model.PotentialModel().fit(frame)
    rec = m.metrics["stage1_panel_imputation"]["censoring_recovery_test"]
    if rec.get("status") != "ok":
        pytest.skip("not enough rows for the recovery test")
    assert rec["mae_censored_em"] < rec["mae_naive_extrapolation"]


def test_tiers_and_call_plan_are_consistent(scored):
    assert set(scored["priority_tier"]).issubset({"A+", "A", "B", "C"})
    # Higher tier must never earn fewer calls.
    means = scored.groupby("priority_tier")["calls_per_quarter"].mean()
    assert means.get("A+", 0) >= means.get("A", 0) >= means.get("B", 0) >= means.get("C", 0)


def test_opportunity_is_non_negative(scored):
    assert (scored["opportunity_claims"] >= 0).all()
    assert (scored["potential"] >= scored["claims"] - 1e-6).all()


# --- optimiser ------------------------------------------------------------

@pytest.fixture(scope="module")
def geo(scored):
    return (
        scored[["lat", "lon"]].to_numpy(),
        scored["calls_per_quarter"].to_numpy().astype(float),
    )


def test_every_prescriber_is_assigned_exactly_once(geo):
    coords, w = geo
    labels, _, _ = optimizer.optimize(coords, w, 10, tolerance=0.15)
    assert len(labels) == len(coords)
    assert labels.min() >= 0 and labels.max() < 10


def test_no_territory_is_empty(geo):
    coords, w = geo
    labels, _, _ = optimizer.optimize(coords, w, 12, tolerance=0.15)
    assert len(np.unique(labels)) == 12


@pytest.mark.parametrize("tol", [0.05, 0.15, 0.30])
def test_workload_stays_near_tolerance(geo, tol):
    """
    Balance is enforced by construction, so loads should sit inside the band
    with only slack from the indivisibility of a single prescriber.
    """
    coords, w = geo
    labels, m, _ = optimizer.optimize(coords, w, 10, tolerance=tol)
    loads = np.array([w[labels == j].sum() for j in range(10)])
    target = w.sum() / 10
    assert loads.max() <= target * (1 + tol) * 1.10
    assert loads.min() >= target * (1 - tol) * 0.90


def test_optimizer_reduces_travel_versus_manual_baseline(geo):
    coords, w = geo
    k = 12
    base = optimizer.baseline_geographic_strips(coords, k)
    bm = optimizer.evaluate(coords, w, base, k)
    _, om, _ = optimizer.optimize(coords, w, k, tolerance=0.15)
    assert om.mean_travel_km < bm.mean_travel_km


def test_tighter_tolerance_costs_travel(geo):
    """
    The core trade-off. Demanding stricter equity should never make driving
    cheaper - if it does, the optimiser is not on its efficient frontier.
    """
    coords, w = geo
    _, tight, _ = optimizer.optimize(coords, w, 12, tolerance=0.03)
    _, loose, _ = optimizer.optimize(coords, w, 12, tolerance=0.30)
    assert tight.mean_travel_km >= loose.mean_travel_km * 0.95


def test_haversine_matches_known_distance():
    """Columbus to Cleveland is about 197 km great-circle."""
    d = optimizer.haversine_matrix(
        np.array([39.9612]), np.array([-82.9988]),
        np.array([41.4993]), np.array([-81.6944]),
    )
    assert 190 < float(d[0, 0]) < 205


def test_single_territory_is_degenerate_but_valid(geo):
    coords, w = geo
    labels, m, _ = optimizer.optimize(coords, w, 1)
    assert (labels == 0).all()
    assert m.workload_cv == pytest.approx(0.0, abs=1e-9)


def test_more_territories_shorten_drives(geo):
    coords, w = geo
    _, few, _ = optimizer.optimize(coords, w, 5, tolerance=0.15)
    _, many, _ = optimizer.optimize(coords, w, 25, tolerance=0.15)
    assert many.mean_travel_km < few.mean_travel_km


def test_optimizer_is_deterministic(geo):
    coords, w = geo
    a, _, _ = optimizer.optimize(coords, w, 8, tolerance=0.15, seed=1)
    b, _, _ = optimizer.optimize(coords, w, 8, tolerance=0.15, seed=1)
    assert np.array_equal(a, b)


def test_rejects_more_territories_than_prescribers():
    coords = np.array([[40.0, -83.0], [41.0, -82.0]])
    w = np.array([1.0, 1.0])
    with pytest.raises(ValueError):
        optimizer.optimize(coords, w, 5)
