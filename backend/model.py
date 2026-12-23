"""
Two-stage HCP potential model.

Stage 1 - Censored panel imputation
    CMS suppresses any beneficiary count below 11, which hides the panel size
    for ~41% of prescribers. We fit a gradient-boosted regressor on the
    *observed* rows and then apply the censoring constraint: a suppressed row is
    known to lie in [1, 10], so the prediction is clipped into that interval.
    The blanking is itself information, not just missingness.

    Validating this is the interesting part. There is no ground truth below 11,
    so accuracy in the censored region is not directly measurable. Instead we
    *raise* the censoring threshold to a level where ground truth still exists
    (hide everything below 25, refit, then score recovery on the 11-24 band).
    That gives an honest estimate of behaviour under censoring.

Stage 2 - Engagement gap
    A second model predicts the claim volume expected of a prescriber with a
    given profile (panel size, specialty, chronic mix, local market). The
    residual between actual and expected is the engagement gap: prescribers
    whose actual volume sits well below their profile-implied volume are the
    untapped targets a field force should prioritise.

Both stages are validated with GroupKFold on city, never a random split. A
random split would put prescribers from the same city on both sides of the
fold and leak local market effects, inflating the score.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

log = logging.getLogger(__name__)

SUPPRESSION_THRESHOLD = 11
RANDOM_STATE = 42

PANEL_FEATURES = [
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
    "log_claims",
]

VOLUME_FEATURES = [
    "log_panel",
    "chronic_index",
    "days_per_claim",
    "is_specialist",
    "is_midlevel",
    "log_city_population",
    "is_metro",
    "log_city_prescriber_count",
]


@dataclass
class StageMetrics:
    r2: float
    mae: float
    n_train: int
    n_test: int
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "r2": round(self.r2, 4),
            "mae": round(self.mae, 4),
            "n_train": self.n_train,
            "n_test": self.n_test,
            **self.extra,
        }


def _new_regressor() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=400,
        learning_rate=0.06,
        max_depth=6,
        min_samples_leaf=25,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=RANDOM_STATE,
    )


def _grouped_cv_score(
    X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, n_splits: int = 5
) -> tuple[float, float]:
    """GroupKFold by city so no city spans train and test."""
    n_groups = len(np.unique(groups))
    n_splits = max(2, min(n_splits, n_groups))
    cv = GroupKFold(n_splits=n_splits)
    r2s, maes = [], []
    for train_idx, test_idx in cv.split(X, y, groups):
        model = _new_regressor()
        model.fit(X.iloc[train_idx], y[train_idx])
        pred = model.predict(X.iloc[test_idx])
        r2s.append(r2_score(y[test_idx], pred))
        maes.append(mean_absolute_error(y[test_idx], pred))
    return float(np.mean(r2s)), float(np.mean(maes))


def _fit_censored(
    obs_X: pd.DataFrame,
    obs_y: np.ndarray,
    cens_X: pd.DataFrame,
    lo: float,
    hi: float,
    n_iter: int = 5,
) -> HistGradientBoostingRegressor:
    """
    EM-style fit when some rows are only known to lie inside an interval.

    Naive approach: train on the observed rows, predict the censored ones,
    clip into [lo, hi]. That fails badly, because a model that has only ever
    seen large panels has no reason to predict small ones - it saturates at
    the clip boundary and is worse than guessing the interval midpoint.

    Instead we treat the censored values as latent:
        E-step  impute each censored row at its current predicted value,
                truncated to the interval it is known to occupy
        M-step  refit on observed + imputed rows together

    A few passes are enough. The model learns the low-volume region from the
    interval constraint itself rather than extrapolating blindly into it.
    """
    est = _new_regressor()
    est.fit(obs_X, obs_y)
    if len(cens_X) == 0:
        return est

    imputed = np.full(len(cens_X), (lo + hi) / 2.0, dtype=float)
    for _ in range(n_iter):
        X_all = pd.concat([obs_X, cens_X], axis=0)
        y_all = np.concatenate([obs_y, np.log1p(imputed)])
        est = _new_regressor()
        est.fit(X_all, y_all)
        imputed = np.clip(np.expm1(est.predict(cens_X)), lo, hi)
    return est


def _censoring_recovery_test(
    df: pd.DataFrame, raised_threshold: int = 25
) -> dict[str, Any]:
    """
    Honest check on behaviour under censoring.

    There is no ground truth below 11, so accuracy in the real censored band
    cannot be measured directly. We simulate it instead: pretend the threshold
    is 25, hide every panel below that, and grade recovery on the 11-24 band -
    rows we deliberately blinded but can still check.

    Three approaches are compared so the benefit is attributable:
      midpoint  guess the middle of the interval, no model at all
      naive     train only on visible rows, predict, clip to the interval
      censored  the EM fit actually used in production
    """
    observed = df[~df["bene_suppressed"]].copy()
    visible = observed[observed["beneficiaries"] >= raised_threshold]
    hidden = observed[
        (observed["beneficiaries"] >= SUPPRESSION_THRESHOLD)
        & (observed["beneficiaries"] < raised_threshold)
    ]
    if len(hidden) < 30 or len(visible) < 100:
        return {"status": "insufficient_data"}

    truth = hidden["beneficiaries"].to_numpy().astype(float)
    lo, hi = float(SUPPRESSION_THRESHOLD), float(raised_threshold - 1)

    midpoint = np.full_like(truth, (lo + hi) / 2.0)

    naive_est = _new_regressor()
    naive_est.fit(
        visible[PANEL_FEATURES], np.log1p(visible["beneficiaries"].to_numpy())
    )
    naive = np.clip(np.expm1(naive_est.predict(hidden[PANEL_FEATURES])), lo, hi)

    cens_est = _fit_censored(
        visible[PANEL_FEATURES],
        np.log1p(visible["beneficiaries"].to_numpy()),
        hidden[PANEL_FEATURES],
        lo,
        hi,
    )
    censored = np.clip(np.expm1(cens_est.predict(hidden[PANEL_FEATURES])), lo, hi)

    mae_mid = float(mean_absolute_error(truth, midpoint))
    mae_naive = float(mean_absolute_error(truth, naive))
    mae_cens = float(mean_absolute_error(truth, censored))

    return {
        "status": "ok",
        "raised_threshold": raised_threshold,
        "n_holdout": int(len(hidden)),
        "mae_midpoint_baseline": round(mae_mid, 3),
        "mae_naive_extrapolation": round(mae_naive, 3),
        "mae_censored_em": round(mae_cens, 3),
        "censored_vs_midpoint_pct": round(100 * (mae_mid - mae_cens) / mae_mid, 1),
        "censored_vs_naive_pct": round(100 * (mae_naive - mae_cens) / mae_naive, 1),
    }


@dataclass
class PotentialModel:
    panel_model: HistGradientBoostingRegressor | None = None
    volume_model: HistGradientBoostingRegressor | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> "PotentialModel":
        work = df.copy()
        work["log_claims"] = np.log1p(work["claims"])
        groups = work["city"].to_numpy()

        # ---------- Stage 1: panel size under censoring ----------
        observed = work[~work["bene_suppressed"]].copy()
        if len(observed) < 50:
            raise ValueError("Too few uncensored rows to fit the panel model")

        y_panel = np.log1p(observed["beneficiaries"].to_numpy())
        r2, mae = _grouped_cv_score(
            observed[PANEL_FEATURES], y_panel, observed["city"].to_numpy()
        )
        # Production fit uses the censored EM, learning from the suppressed
        # rows via the interval [1, 10] they are known to occupy.
        censored_rows = work[work["bene_suppressed"]]
        self.panel_model = _fit_censored(
            observed[PANEL_FEATURES],
            y_panel,
            censored_rows[PANEL_FEATURES],
            lo=1.0,
            hi=float(SUPPRESSION_THRESHOLD - 1),
        )

        stage1 = StageMetrics(
            r2=r2,
            mae=mae,
            n_train=int(len(observed)),
            n_test=int(work["bene_suppressed"].sum()),
            extra={
                "target": "log1p(beneficiaries)",
                "validation": "GroupKFold(5) by city",
                "suppressed_share_pct": round(
                    100 * float(work["bene_suppressed"].mean()), 1
                ),
                "censoring_recovery_test": _censoring_recovery_test(work),
            },
        )
        self.metrics["stage1_panel_imputation"] = stage1.as_dict()

        # Impute panels, honouring the censoring interval.
        work["panel"] = work["beneficiaries"]
        suppressed = work["bene_suppressed"].to_numpy()
        if suppressed.any():
            pred = np.expm1(
                self.panel_model.predict(work.loc[suppressed, PANEL_FEATURES])
            )
            work.loc[suppressed, "panel"] = np.clip(
                pred, 1, SUPPRESSION_THRESHOLD - 1
            )
        work["panel"] = work["panel"].clip(lower=1)
        work["log_panel"] = np.log1p(work["panel"])

        # ---------- Stage 2: expected volume for the profile ----------
        y_vol = np.log1p(work["claims"].to_numpy())
        r2v, maev = _grouped_cv_score(work[VOLUME_FEATURES], y_vol, groups)
        self.volume_model = _new_regressor()
        self.volume_model.fit(work[VOLUME_FEATURES], y_vol)

        self.metrics["stage2_expected_volume"] = StageMetrics(
            r2=r2v,
            mae=maev,
            n_train=int(len(work)),
            n_test=int(len(work)),
            extra={
                "target": "log1p(claims)",
                "validation": "GroupKFold(5) by city",
            },
        ).as_dict()

        self.metrics["feature_importance"] = self._importance(work, y_vol)
        return self

    def _importance(self, work: pd.DataFrame, y: np.ndarray) -> list[dict[str, Any]]:
        """Permutation importance - model agnostic, and it respects correlations."""
        assert self.volume_model is not None
        sample = work.sample(min(2000, len(work)), random_state=RANDOM_STATE)
        y_sample = np.log1p(sample["claims"].to_numpy())
        result = permutation_importance(
            self.volume_model,
            sample[VOLUME_FEATURES],
            y_sample,
            n_repeats=6,
            random_state=RANDOM_STATE,
            scoring="r2",
        )
        pairs = sorted(
            zip(VOLUME_FEATURES, result.importances_mean, result.importances_std),
            key=lambda p: -p[1],
        )
        return [
            {"feature": f, "importance": round(float(m), 4), "std": round(float(s), 4)}
            for f, m, s in pairs
        ]

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Attach panel, expected volume, engagement gap and priority tier."""
        assert self.panel_model is not None and self.volume_model is not None
        out = df.copy()
        out["log_claims"] = np.log1p(out["claims"])

        out["panel"] = out["beneficiaries"]
        suppressed = out["bene_suppressed"].to_numpy()
        if suppressed.any():
            pred = np.expm1(self.panel_model.predict(out.loc[suppressed, PANEL_FEATURES]))
            out.loc[suppressed, "panel"] = np.clip(pred, 1, SUPPRESSION_THRESHOLD - 1)
        out["panel"] = out["panel"].clip(lower=1)
        out["log_panel"] = np.log1p(out["panel"])

        expected = np.expm1(self.volume_model.predict(out[VOLUME_FEATURES]))
        out["expected_claims"] = expected.clip(min=0)

        # Engagement gap in log space keeps it scale-free, so a 20-claim
        # prescriber and a 500-claim prescriber are comparable.
        out["engagement_gap"] = np.log1p(out["expected_claims"]) - np.log1p(out["claims"])

        # Opportunity: absolute claims a prescriber "should" be writing but is
        # not. Only positive gaps count as headroom.
        out["opportunity_claims"] = (out["expected_claims"] - out["claims"]).clip(lower=0)

        # Potential = current volume plus realistic headroom. This is the
        # quantity the field force is really allocating effort against.
        out["potential"] = out["claims"] + out["opportunity_claims"]

        # Deciles drive call-plan frequency downstream.
        out["potential_decile"] = (
            pd.qcut(out["potential"].rank(method="first"), 10, labels=False) + 1
        )
        out["priority_tier"] = pd.cut(
            out["potential_decile"],
            bins=[0, 4, 7, 9, 10],
            labels=["C", "B", "A", "A+"],
        ).astype(str)

        # Call frequency per quarter by tier - the standard pharma call plan.
        freq = {"A+": 12, "A": 8, "B": 4, "C": 1}
        out["calls_per_quarter"] = out["priority_tier"].map(freq).fillna(1).astype(int)
        return out
