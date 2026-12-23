# AlignRx — Pharma Field-Force Territory Alignment

Decide which physicians a pharmaceutical sales team should call on, and how to
carve them into territories that are both geographically tight and fairly
loaded — using real CMS Medicare Part D prescribing data.

Two things have to happen, in order:

1. **Score the market.** Which prescribers have headroom the brand isn't
   capturing? A two-stage model estimates each prescriber's patient panel and
   the volume their profile implies, and flags the gap.
2. **Divide the map.** Given those scores, assign ~10,600 Ohio prescribers to
   *N* field reps so that no rep is overloaded and total driving is minimised.

Objective (2) fights itself: compact territories are unequal, equal
territories sprawl. The interesting part of this project is refusing to pick
one and instead exposing the exchange rate between them.

---

## Quick start

```bash
git clone <your-repo-url> && cd alignrx
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Download the real CMS extract (~10,600 rows, 1-3 min, no API key needed)
python scripts/fetch_data.py --brand Eliquis --state OH

uvicorn backend.main:app --reload
```

Open <http://127.0.0.1:8000>.

Without the fetch step the app still runs, on a synthetic development dataset,
and says so in a banner. **Nothing produced from synthetic data should ever be
quoted as a result.**

Run the tests:

```bash
pytest -q          # 23 tests
```

---

## The data

[CMS Medicare Part D Prescribers — by Provider and Drug][cms], ~28M rows,
public and de-identified. Queries are filtered server-side by brand and state,
so only the ~10,600 rows for Eliquis in Ohio cross the wire.

There are no patient-level records anywhere in this dataset or this project.

### The wrinkle that shapes everything

CMS suppresses any beneficiary count below 11 to protect privacy. The field
comes back blank. In this extract that hits **41.3% of prescribers** (4,374 of
10,600).

The tempting move is to drop those rows. It is also wrong, because suppression
is not random — it is a direct function of the thing being measured. Suppressed
prescribers are systematically the *small* ones. Drop them and you bias every
estimate upward and leave 41% of prescribers off the target list. They are
small, though: together they hold about 9.5% of claims. `/api/suppression-impact` quantifies exactly what that shortcut costs.

So suppressed rows are kept, and treated as **left-censored at 11**: the value
is unknown but is known to lie in [1, 10]. The blanking is information.

---

## Method

### Stage 1 — panel size under censoring

Gradient-boosted regression on log panel size, fitted with an EM loop:

- **E-step** — impute each censored row at its current prediction, truncated
  to the interval it is known to occupy
- **M-step** — refit on observed and imputed rows together

Naively training on visible rows and clipping fails: a model that has only
seen large panels saturates at the clip boundary. The EM version learns the
low-volume region from the interval constraint itself.

### Stage 2 — expected volume and the engagement gap

A second model predicts the claim volume expected of a prescriber with a given
profile — panel size, specialty, chronic-therapy mix, local market density.
The residual against actual volume is the **engagement gap**. Large positive
gap plus large panel equals a call worth making.

Prescribers are decile-ranked into A+/A/B/C tiers, and each tier maps to a
call frequency — the standard pharma call plan, and the workload input the
optimiser balances.

### Stage 3 — territory alignment

Capacity-constrained Lloyd iteration:

- **Assign** every prescriber to a territory subject to
  `mean × (1 ± tolerance)` on call load. Both bounds are enforced. Capping only
  the maximum lets dense metro territories fill while remote ones starve,
  producing a legal alignment where one rep has ten prescribers and another
  four hundred.
- **Move** each centroid to the workload-weighted centre of what it received.
- Repeat to convergence, keeping the best feasible iterate.

Within a pass, prescribers are placed in descending order of **regret** — the
penalty for missing their first choice. Someone whose nearest two territories
are 5 km and 80 km apart is placed first; someone equidistant between two can
wait.

`tolerance` is a genuine business dial, not a hyperparameter. `/api/frontier`
sweeps it and returns the efficient frontier.

---

## Validation

**GroupKFold on city, never a random split.** Prescribers from one city must
not straddle train and test — local market effects leak, and the score
flatters itself.

**The censoring recovery test.** There is no ground truth below 11, so
accuracy in the real censored band cannot be measured. Instead the threshold
is *raised* to 25, everything below is hidden, and recovery is graded on the
11–24 band — rows deliberately blinded but still checkable. Three approaches
are compared: interval midpoint, naive extrapolation, and the censored EM.

### What that test actually shows

On the real Ohio extract the censored EM beats naive extrapolation by ~49%
(MAE 4.10 vs 7.98), **but a plain interval-midpoint guess (3.68) beats both.** That is reported rather
than buried, and it is the honest read: when an interval is only 10 units
wide, there is very little for a model to add.

The value of the censoring machinery is therefore **not** precision inside
[1, 10]. It is that ~41% of prescribers stay in the analysis at all, with a
defensible value attached, instead of being deleted. Retention is the win;
in-interval accuracy is a rounding error.

---

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/dataset` | Row counts, suppression rate, tier and specialty mix |
| `GET /api/model` | Stage 1/2 metrics, censoring recovery test, feature importance |
| `GET /api/suppression-impact` | What dropping suppressed rows would cost |
| `POST /api/align` | Run an alignment; returns metrics, territories, map points |
| `GET /api/frontier` | Travel/equity efficiency frontier across tolerances |
| `GET /api/prescribers` | Ranked target list, filterable by tier and territory |

Interactive docs at `/docs`.

---

## Layout

```
backend/
  cms.py         CMS API client, pagination, disk cache
  features.py    cleaning, offline geocoding, feature engineering
  model.py       two-stage potential model, censored EM, validation
  optimizer.py   capacity-constrained clustering, metrics, baseline
  main.py        FastAPI app + static hosting
frontend/        dashboard (no build step, no framework)
scripts/
  fetch_data.py     download the real extract
  make_dev_data.py  synthetic fallback for offline work and CI
tests/           23 tests
```

Geocoding runs offline from a bundled gazetteer — no API key, no rate limit,
and deterministic, so rerunning the pipeline reproduces the same territories.

The frontend is deliberately framework-free: one container, no build step, and
the data flow stays readable end to end.

---

## Deployment

Docker:

```bash
docker build -t alignrx .
docker run -p 8000:8000 alignrx
```

`render.yaml` is included for one-click deploy on [Render](https://render.com).
See `docs/DEPLOY.md` for the click-by-click.

Note the free tier has no persistent disk, so the container fetches the CMS
extract on first boot (~1-3 min cold start).

---

## Limitations

Worth stating plainly, because a model this opinionated invites the questions:

- **Medicare Part D only.** No commercial or cash-pay volume, so the picture
  skews older and Medicare-eligible. Real commercial targeting would blend in
  IQVIA or Symphony data.
- **"Expected volume" is a peer benchmark, not a causal estimate.** A gap means
  a prescriber writes less than similar prescribers do. It does not prove a
  call would close that gap. Testing that needs an experiment, not a residual.
- **City-centroid geography.** Distances are city-to-city; real alignment uses
  practice addresses and road networks, so absolute km are optimistic. Relative
  comparisons between alignments still hold.
- **Travel is straight-line.** Haversine, not drive time. Directionally right,
  systematically low.
- **The optimiser is a heuristic.** Capacity-constrained Lloyd with regret
  ordering, not a MILP. Fast and feasible by construction, not provably optimal.
- **No contiguity constraint.** Territories can be non-contiguous. Real
  alignments usually require contiguity, which needs a graph-partitioning
  formulation.

---

## Data use

CMS Medicare Part D data is public and de-identified. Prescriber names and NPIs
are already public record; no patient-level data exists in this dataset.
AlignRx is an independent portfolio project, not affiliated with CMS or any
pharmaceutical manufacturer, and the brand used is an illustrative example.

[cms]: https://data.cms.gov/provider-summary-by-type-of-service/medicare-part-d-prescribers
