"""
AlignRx API.

Serves the territory alignment engine and the static dashboard. The dataset is
loaded and the model fitted once on first use, then held in memory - fitting
takes a couple of seconds and the alignment itself runs per-request, so the
dashboard sliders stay interactive.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import cms, features, model as model_mod, optimizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
log = logging.getLogger("alignrx")

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT / "frontend"
DATA_DIR = ROOT / "data"

BRAND = os.getenv("ALIGNRX_BRAND", "Eliquis")
STATE = os.getenv("ALIGNRX_STATE", "OH")
# When the real CMS extract is absent the app falls back to the synthetic dev
# set so a fresh clone still runs. The response always says which one is live.
ALLOW_SYNTHETIC = os.getenv("ALIGNRX_ALLOW_SYNTHETIC", "1") == "1"

app = FastAPI(
    title="AlignRx",
    description="Pharma field-force territory alignment on CMS Medicare Part D data",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AlignRequest(BaseModel):
    n_territories: int = Field(12, ge=1, le=120, description="Number of field reps")
    tolerance: float = Field(
        0.15, ge=0.01, le=0.60, description="Allowed workload deviation from the mean"
    )
    max_map_points: int = Field(4000, ge=100, le=20000)


class _State:
    scored: pd.DataFrame | None = None
    metrics: dict[str, Any] = {}
    source: str = "unloaded"
    is_real: bool = False
    fitted_at: float = 0.0


STATE_CACHE = _State()
# FastAPI runs sync `def` endpoints in a thread pool, so several requests can
# land concurrently - e.g. a dashboard page load firing off multiple panel
# fetches at once. Without this lock, every one of those threads sees
# STATE_CACHE.scored as None simultaneously and independently reloads and
# refits the full model in parallel, each competing with the others for CPU.
# The check-then-fit in get_state() has to be a single critical section.
_FIT_LOCK = threading.Lock()


def _load_rows() -> tuple[list[dict[str, Any]], str, bool]:
    rows = cms.load_local(BRAND, STATE)
    if rows:
        return rows, f"CMS Medicare Part D API - {BRAND}, {STATE}", True

    dev = DATA_DIR / "dev_synthetic.json"
    if ALLOW_SYNTHETIC and dev.exists():
        log.warning(
            "Real CMS extract not found. Falling back to SYNTHETIC dev data. "
            "Run `python scripts/fetch_data.py` for real numbers."
        )
        return json.loads(dev.read_text()), "SYNTHETIC development data", False

    raise HTTPException(
        status_code=503,
        detail=(
            "No dataset available. Run `python scripts/fetch_data.py "
            f"--brand {BRAND} --state {STATE}` to download the real CMS extract."
        ),
    )


def get_state() -> _State:
    """Load data and fit the model once, lazily, even under concurrent requests."""
    if STATE_CACHE.scored is not None:
        return STATE_CACHE

    with _FIT_LOCK:
        # Re-check inside the lock: another thread may have finished fitting
        # while this one was waiting to acquire it.
        if STATE_CACHE.scored is not None:
            return STATE_CACHE

        started = time.time()
        rows, source, is_real = _load_rows()
        frame = features.build(rows)
        potential = model_mod.PotentialModel().fit(frame)

        STATE_CACHE.scored = potential.score(frame)
        STATE_CACHE.metrics = potential.metrics
        STATE_CACHE.source = source
        STATE_CACHE.is_real = is_real
        STATE_CACHE.fitted_at = time.time()
        log.info("Loaded %d prescribers in %.1fs", len(frame), time.time() - started)
        return STATE_CACHE


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "brand": BRAND, "state": STATE}


@app.get("/api/dataset")
def dataset() -> dict[str, Any]:
    st = get_state()
    df = st.scored
    assert df is not None
    return {
        "source": st.source,
        "is_real_data": st.is_real,
        "brand": BRAND,
        "state": STATE,
        "n_prescribers": int(len(df)),
        "n_cities": int(df["city"].nunique()),
        "suppressed_share_pct": round(100 * float(df["bene_suppressed"].mean()), 1),
        "total_claims": int(df["claims"].sum()),
        "total_drug_cost_usd": round(float(df["drug_cost"].sum()), 2),
        "total_calls_per_quarter": int(df["calls_per_quarter"].sum()),
        "geocode_exact_pct": round(100 * float(df["geocode_exact"].mean()), 1),
        "tier_counts": df["priority_tier"].value_counts().to_dict(),
        "specialty_mix": df["specialty_grouped"].value_counts().head(8).to_dict(),
    }


@app.get("/api/model")
def model_metrics() -> dict[str, Any]:
    st = get_state()
    return {"source": st.source, **st.metrics}


@app.get("/api/suppression-impact")
def suppression_impact() -> dict[str, Any]:
    """
    What dropping CMS-suppressed prescribers would cost you.

    The tempting shortcut is to discard rows with no beneficiary count. This
    quantifies what that shortcut throws away - and because suppression tracks
    panel size, what it throws away is most of the long tail of the market.
    """
    st = get_state()
    df = st.scored
    assert df is not None
    supp = df[df["bene_suppressed"]]
    kept = df[~df["bene_suppressed"]]
    total_pot = float(df["potential"].sum())
    return {
        "n_suppressed": int(len(supp)),
        "n_observed": int(len(kept)),
        "suppressed_share_pct": round(100 * len(supp) / max(len(df), 1), 1),
        "potential_lost_if_dropped_pct": round(
            100 * float(supp["potential"].sum()) / max(total_pot, 1e-9), 1
        ),
        "claims_lost_if_dropped_pct": round(
            100 * float(supp["claims"].sum()) / max(float(df["claims"].sum()), 1e-9), 1
        ),
        "targets_lost_if_dropped": int((supp["priority_tier"].isin(["A", "A+"])).sum()),
        "median_claims_suppressed": float(supp["claims"].median()),
        "median_claims_observed": float(kept["claims"].median()),
    }


@lru_cache(maxsize=64)
def _align_cached(k: int, tolerance: float) -> str:
    st = get_state()
    df = st.scored
    assert df is not None

    coords = df[["lat", "lon"]].to_numpy()
    weights = df["calls_per_quarter"].to_numpy().astype(float)
    potential = df["potential"].to_numpy()

    baseline_labels = optimizer.baseline_geographic_strips(coords, k)
    baseline = optimizer.evaluate(coords, weights, baseline_labels, k, tolerance)

    labels, metrics, history = optimizer.optimize(
        coords, weights, k, tolerance=tolerance
    )
    summary = optimizer.territory_summary(labels, coords, weights, potential, k)

    payload = {
        "n_territories": k,
        "tolerance": tolerance,
        "baseline": baseline.as_dict(),
        "optimized": metrics.as_dict(),
        "delta": {
            "travel_pct": round(
                100
                * (metrics.mean_travel_km - baseline.mean_travel_km)
                / max(baseline.mean_travel_km, 1e-9),
                1,
            ),
            "workload_cv_pct": round(
                100
                * (metrics.workload_cv - baseline.workload_cv)
                / max(baseline.workload_cv, 1e-9),
                1,
            ),
            "total_km_saved": round(
                baseline.total_travel_km - metrics.total_travel_km, 1
            ),
        },
        "territories": summary,
        "convergence": history,
        "labels": labels.tolist(),
    }
    return json.dumps(payload)


@app.post("/api/align")
def align(req: AlignRequest) -> dict[str, Any]:
    st = get_state()
    df = st.scored
    assert df is not None
    if req.n_territories > len(df):
        raise HTTPException(400, "More territories than prescribers")

    result = json.loads(_align_cached(req.n_territories, round(req.tolerance, 4)))
    labels = np.array(result.pop("labels"))

    # Downsample for the map only. Metrics above are computed on every row.
    plot = df[["lat", "lon", "city", "specialty_grouped", "priority_tier",
               "potential", "claims", "calls_per_quarter"]].copy()
    plot["territory"] = labels
    if len(plot) > req.max_map_points:
        plot = plot.sample(req.max_map_points, random_state=42)

    result["points"] = [
        {
            "lat": round(float(r.lat), 5),
            "lon": round(float(r.lon), 5),
            "t": int(r.territory),
            "tier": r.priority_tier,
            "city": r.city,
            "spec": r.specialty_grouped,
            "pot": round(float(r.potential), 1),
            "clm": int(r.claims),
        }
        for r in plot.itertuples()
    ]
    result["points_shown"] = len(plot)
    result["points_total"] = int(len(df))
    return result


@lru_cache(maxsize=64)
def _frontier_cached(k: int, points: int) -> dict[str, Any]:
    st = get_state()
    df = st.scored
    assert df is not None
    coords = df[["lat", "lon"]].to_numpy()
    weights = df["calls_per_quarter"].to_numpy().astype(float)

    tolerances = np.linspace(0.02, 0.40, points)
    base_labels = optimizer.baseline_geographic_strips(coords, k)
    base = optimizer.evaluate(coords, weights, base_labels, k, 0.15)

    curve = []
    for tol in tolerances:
        _, m, _ = optimizer.optimize(coords, weights, k, tolerance=float(tol))
        curve.append(
            {
                "tolerance": round(float(tol), 3),
                "mean_travel_km": round(m.mean_travel_km, 2),
                "workload_cv": round(m.workload_cv, 4),
                "max_min_ratio": round(m.max_min_ratio, 3),
            }
        )
    return {
        "n_territories": k,
        "baseline": {
            "mean_travel_km": round(base.mean_travel_km, 2),
            "workload_cv": round(base.workload_cv, 4),
            "max_min_ratio": round(base.max_min_ratio, 3),
        },
        "curve": curve,
    }


@app.get("/api/frontier")
def frontier(
    k: int = Query(12, ge=1, le=120),
    points: int = Query(6, ge=3, le=12),
) -> dict[str, Any]:
    """
    Travel / equity efficiency frontier.

    Sweeps the workload tolerance so the business can see the exchange rate
    between rep equity and windshield time, instead of being handed one
    alignment and told to trust it. The sweep itself is ~6 optimizer runs and
    costs real time, so - same as /api/align - it's cached by (k, points)
    rather than recomputed on every page load or refresh.
    """
    return _frontier_cached(k, points)


@app.get("/api/prescribers")
def prescribers(
    # Optional[...] rather than `str | None`. FastAPI evaluates these
    # annotations at import time to build the request schema, and the PEP 604
    # pipe syntax only exists from Python 3.10. Using it here crashes the
    # server on startup for anyone on 3.9 - which is still the default
    # interpreter shipped with macOS Command Line Tools.
    tier: Optional[str] = Query(None, description="A+, A, B or C"),
    territory: Optional[int] = Query(None, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    n_territories: int = Query(12, ge=1, le=120),
    tolerance: float = Query(0.15, ge=0.01, le=0.60),
) -> dict[str, Any]:
    st = get_state()
    df = st.scored
    assert df is not None

    view = df.copy()
    if territory is not None:
        labels = np.array(json.loads(_align_cached(n_territories, round(tolerance, 4)))["labels"])
        view = view[labels == territory]
    if tier:
        view = view[view["priority_tier"] == tier]

    view = view.sort_values("opportunity_claims", ascending=False).head(limit)
    cols = [
        "npi", "last_name", "first_name", "city", "specialty", "claims",
        "panel", "expected_claims", "opportunity_claims", "potential",
        "priority_tier", "calls_per_quarter", "bene_suppressed",
    ]
    records = view[cols].round(2).to_dict(orient="records")
    return {"count": len(records), "prescribers": records}


# Static dashboard ---------------------------------------------------------
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")
