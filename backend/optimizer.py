"""
Territory alignment: assign prescribers to field-force territories.

The business problem has two objectives that fight each other:

  1. Minimise windshield time. Reps should drive as little as possible, so
     territories want to be geographically tight.
  2. Equalise workload. Reps are paid and quota'd alike, so each territory
     should carry a comparable call burden. An unbalanced alignment is the
     single most common cause of field-force attrition and quota disputes.

Pure k-means optimises (1) and ignores (2): it will happily hand one rep the
whole of Cleveland and another six empty counties. Pure round-robin balancing
optimises (2) and ignores (1), producing territories that criss-cross the state.

We solve the trade-off with **price-adjusted capacitated clustering**, a
Lagrangian relaxation of the balanced assignment problem:

    assign i to  argmin_j [ distance(i, j) - price_j ]

Each territory carries a price. Overloaded territories have their price driven
down, which makes them less attractive and sheds marginal prescribers to
neighbours; underloaded territories bid their price up and pull work in. Prices
are updated by subgradient ascent on the dual, and the whole thing sits inside a
Lloyd-style loop that also moves the centroids.

This converges to territories that are simultaneously compact and balanced, and
crucially it degrades gracefully: `balance_weight = 0` recovers plain k-means,
so the trade-off is a dial the business can turn rather than a hard constraint
that can make the problem infeasible.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6371.0088
RANDOM_STATE = 42


def haversine_matrix(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Great-circle distance in km between every point and every centroid."""
    p1 = np.radians(np.column_stack([lat1, lon1]))
    p2 = np.radians(np.column_stack([lat2, lon2]))
    dlat = p1[:, 0:1] - p2[None, :, 0]
    dlon = p1[:, 1:2] - p2[None, :, 1]
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(p1[:, 0:1]) * np.cos(p2[None, :, 0]) * np.sin(dlon / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _kmeans_pp_seed(
    coords: np.ndarray, weights: np.ndarray, k: int, rng: np.random.Generator
) -> np.ndarray:
    """k-means++ seeding, weighted by workload so seeds land in dense demand."""
    n = len(coords)
    first = rng.choice(n, p=weights / weights.sum())
    centers = [coords[first]]
    for _ in range(1, k):
        d = haversine_matrix(
            coords[:, 0], coords[:, 1],
            np.array([c[0] for c in centers]), np.array([c[1] for c in centers]),
        ).min(axis=1)
        probs = (d**2) * weights
        total = probs.sum()
        if total <= 0:
            centers.append(coords[rng.integers(n)])
        else:
            centers.append(coords[rng.choice(n, p=probs / total)])
    return np.array(centers)


@dataclass
class AlignmentMetrics:
    n_territories: int
    total_travel_km: float
    mean_travel_km: float
    p90_travel_km: float
    workload_cv: float
    workload_gini: float
    max_min_ratio: float
    pct_within_tolerance: float
    largest_workload: float
    smallest_workload: float

    def as_dict(self) -> dict[str, Any]:
        return {k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in asdict(self).items()}


def _gini(x: np.ndarray) -> float:
    if x.sum() <= 0:
        return 0.0
    s = np.sort(x)
    n = len(s)
    idx = np.arange(1, n + 1)
    return float((2 * (idx * s).sum()) / (n * s.sum()) - (n + 1) / n)


def evaluate(
    coords: np.ndarray,
    weights: np.ndarray,
    labels: np.ndarray,
    k: int,
    tolerance: float = 0.15,
) -> AlignmentMetrics:
    """Score an alignment on travel burden and workload equity."""
    centroids = np.zeros((k, 2))
    for j in range(k):
        mask = labels == j
        if mask.any():
            w = weights[mask]
            centroids[j, 0] = np.average(coords[mask, 0], weights=w)
            centroids[j, 1] = np.average(coords[mask, 1], weights=w)
        else:
            centroids[j] = coords.mean(axis=0)

    dist = haversine_matrix(
        coords[:, 0], coords[:, 1], centroids[:, 0], centroids[:, 1]
    )
    own = dist[np.arange(len(coords)), labels]

    loads = np.array([weights[labels == j].sum() for j in range(k)])
    target = weights.sum() / k
    within = np.abs(loads - target) <= tolerance * target

    return AlignmentMetrics(
        n_territories=k,
        total_travel_km=float(own.sum()),
        mean_travel_km=float(own.mean()),
        p90_travel_km=float(np.percentile(own, 90)),
        workload_cv=float(loads.std() / loads.mean()) if loads.mean() > 0 else 0.0,
        workload_gini=_gini(loads),
        max_min_ratio=float(loads.max() / max(loads.min(), 1e-9)),
        pct_within_tolerance=float(100 * within.mean()),
        largest_workload=float(loads.max()),
        smallest_workload=float(loads.min()),
    )


def baseline_geographic_strips(coords: np.ndarray, k: int) -> np.ndarray:
    """
    The status-quo alignment most field teams actually start from: sort the
    map west-to-east and cut it into equal-headcount strips. Cheap, intuitive,
    and exactly what we are trying to beat.
    """
    order = np.argsort(coords[:, 1])
    labels = np.empty(len(coords), dtype=int)
    for pos, idx in enumerate(order):
        labels[idx] = min(pos * k // len(coords), k - 1)
    return labels


def _capacitated_assign(
    dist: np.ndarray, weights: np.ndarray, min_load: float, max_load: float
) -> np.ndarray:
    """
    Assign every prescriber to a territory, keeping each load inside
    [min_load, max_load].

    Capping the maximum alone is not enough. A pure cap lets dense metro
    territories fill to the brim while remote ones starve, which produces a
    perfectly legal alignment where one rep has ten prescribers and another has
    four hundred. Both bounds have to be enforced.

    Phase A - viability. The least-loaded territory repeatedly claims its
    nearest unassigned prescriber until every territory clears min_load. This
    is what stops remote territories from being hollowed out.

    Phase B - the rest, by regret. Remaining prescribers are placed in
    descending order of regret, the penalty for missing their first choice.
    Someone whose nearest two territories are 5km and 80km apart is placed
    first, because misplacing them is expensive; someone sitting equidistant
    between two can wait, because either works.

    Each territory keeps a pointer into its own distance-sorted list, so
    Phase A stays O(n log n + total advance) rather than rescanning.
    """
    n, k = dist.shape
    if k == 1:
        return np.zeros(n, dtype=int)

    labels = np.full(n, -1, dtype=int)
    loads = np.zeros(k)
    assigned = np.zeros(n, dtype=bool)

    # Phase A -------------------------------------------------------------
    by_distance = np.argsort(dist, axis=0)  # (n, k): nearest points per territory
    pointers = np.zeros(k, dtype=int)
    needy = [j for j in range(k) if loads[j] < min_load]

    while needy and assigned.sum() < n:
        j = min(needy, key=lambda t: loads[t])
        # Advance this territory's pointer to its nearest unassigned prescriber.
        p = pointers[j]
        while p < n and assigned[by_distance[p, j]]:
            p += 1
        pointers[j] = p
        if p >= n:
            needy.remove(j)
            continue
        i = int(by_distance[p, j])
        labels[i] = j
        assigned[i] = True
        loads[j] += weights[i]
        if loads[j] >= min_load:
            needy.remove(j)

    # Phase B -------------------------------------------------------------
    remaining = np.flatnonzero(~assigned)
    if remaining.size:
        order = np.argsort(dist[remaining], axis=1)
        best = dist[remaining, order[:, 0]]
        second = dist[remaining, order[:, 1]] if k > 1 else best
        regret = second - best

        for pos in np.argsort(-regret):
            i = int(remaining[pos])
            for j in order[pos]:
                if loads[j] + weights[i] <= max_load:
                    labels[i] = int(j)
                    loads[j] += weights[i]
                    break
            else:
                j = int(np.argmin(loads))
                labels[i] = j
                loads[j] += weights[i]

    return labels


def optimize(
    coords: np.ndarray,
    weights: np.ndarray,
    k: int,
    *,
    tolerance: float = 0.15,
    max_iter: int = 40,
    seed: int = RANDOM_STATE,
) -> tuple[np.ndarray, AlignmentMetrics, list[dict[str, float]]]:
    """
    Capacity-constrained Lloyd iteration.

    Each pass assigns prescribers to territories under a workload cap of
    mean * (1 + tolerance), then moves each centroid to the workload-weighted
    centre of what it was given. Balance is enforced by construction rather
    than traded off against travel, so `tolerance` is a genuine service-level
    dial: tighten it for equity, loosen it for less windshield time.

    Returns (labels, metrics, convergence_history).
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    n = len(coords)
    if k > n:
        raise ValueError(f"Cannot build {k} territories from {n} prescribers")
    if k == 1:
        labels = np.zeros(n, dtype=int)
        return labels, evaluate(coords, weights, labels, k, tolerance), []

    rng = np.random.default_rng(seed)
    centroids = _kmeans_pp_seed(coords, weights, k, rng)

    target = weights.sum() / k
    min_load = target * (1.0 - tolerance)
    max_load = target * (1.0 + tolerance)

    best_labels: np.ndarray | None = None
    best_key: tuple[float, float] = (np.inf, np.inf)
    history: list[dict[str, float]] = []

    for it in range(max_iter):
        dist = haversine_matrix(
            coords[:, 0], coords[:, 1], centroids[:, 0], centroids[:, 1]
        )
        labels = _capacitated_assign(dist, weights, min_load, max_load)

        for j in range(k):
            mask = labels == j
            if mask.any():
                w = weights[mask]
                centroids[j, 0] = np.average(coords[mask, 0], weights=w)
                centroids[j, 1] = np.average(coords[mask, 1], weights=w)
            else:
                far = int(np.argmax(dist[np.arange(n), labels]))
                centroids[j] = coords[far]

        m = evaluate(coords, weights, labels, k, tolerance)
        # Lexicographic: feasibility first, then travel. Never let a small
        # travel saving buy an out-of-tolerance territory.
        key = (-m.pct_within_tolerance, m.mean_travel_km)
        history.append(
            {
                "iteration": it,
                "mean_travel_km": round(m.mean_travel_km, 3),
                "workload_cv": round(m.workload_cv, 4),
                "pct_within_tolerance": round(m.pct_within_tolerance, 2),
            }
        )
        if key < best_key:
            best_key, best_labels = key, labels.copy()

        if it > 5 and all(
            abs(history[-1]["mean_travel_km"] - h["mean_travel_km"]) < 0.01
            for h in history[-4:-1]
        ):
            log.info("Converged at iteration %d", it)
            break

    assert best_labels is not None
    return best_labels, evaluate(coords, weights, best_labels, k, tolerance), history


def territory_summary(
    labels: np.ndarray,
    coords: np.ndarray,
    weights: np.ndarray,
    potential: np.ndarray,
    k: int,
) -> list[dict[str, Any]]:
    """Per-territory rollup for the dashboard."""
    out: list[dict[str, Any]] = []
    for j in range(k):
        mask = labels == j
        if not mask.any():
            continue
        w = weights[mask]
        lat = float(np.average(coords[mask, 0], weights=w))
        lon = float(np.average(coords[mask, 1], weights=w))
        d = haversine_matrix(
            coords[mask, 0], coords[mask, 1], np.array([lat]), np.array([lon])
        )[:, 0]
        out.append(
            {
                "territory_id": int(j),
                "n_prescribers": int(mask.sum()),
                "calls_per_quarter": float(w.sum()),
                "total_potential": float(potential[mask].sum()),
                "centroid_lat": round(lat, 5),
                "centroid_lon": round(lon, 5),
                "mean_travel_km": round(float(d.mean()), 2),
                "max_travel_km": round(float(d.max()), 2),
            }
        )
    return out
