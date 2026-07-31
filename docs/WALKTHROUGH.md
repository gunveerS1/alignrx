# AlignRx — walkthrough

Read this before you talk about the project. Every design decision is here in
plain language, with the reasoning, so you can defend it rather than recite it.

If you only have twenty minutes, read **The one-minute version**, **The three
decisions**, and **Questions you will be asked**.

---

## The one-minute version

> A pharma brand team has a sales force and a state full of prescribers. Two
> questions: who is worth calling on, and how do you split them between reps?
>
> I built both halves on real CMS Medicare Part D data — about 10,600
> prescribers of a single anticoagulant in Ohio.
>
> The first half is a model that estimates each prescriber's patient panel and
> the volume their profile implies, then flags the gap between that and what
> they actually write. The second half assigns those prescribers to territories
> that minimise driving subject to a cap on how unequal rep workloads can be.
>
> The part I found most interesting is that CMS hides any beneficiary count
> below 11, which affects about 60% of prescribers. The obvious move is to drop
> those rows. That is exactly wrong, because suppression is a function of the
> thing you're measuring — the hidden ones are systematically the small ones.
> So I treated them as left-censored rather than missing.

Then stop and let them ask.

---

## Why this problem

Territory alignment and HCP targeting are the foundational problems of pharma
commercial analytics. If you are asked why you chose it, the honest answer is
good: it is a problem where the analytics has an obvious owner, an obvious
decision attached, and a measurable cost of getting it wrong. Reps quit over
unfair territories.

---

## The three decisions

### 1. Suppressed data is censored, not missing

CMS blanks any beneficiary count below 11 to protect privacy.

The distinction matters. **Missing** means you don't know the value.
**Censored** means you don't know the value *but you know the range* — here,
1 to 10. That's real information, and dropping the row throws it away along
with the row.

It also isn't missing at random. Suppression happens precisely because the
count is small, so the hidden rows are the small prescribers. Drop them and
every downstream number is biased upward, and your target list quietly loses
most of the market.

`/api/suppression-impact` quantifies this. On the dev data, dropping suppressed
rows loses ~26% of total market potential and 31 A/A+ targets.

**How I handled it.** An EM loop. Impute each censored row at the model's
current prediction, truncated into [1, 10]; refit on observed plus imputed
together; repeat. The model learns the low-volume region from the constraint
instead of extrapolating blindly into it.

### 2. Validation splits by city, not at random

Prescribers in the same city share a market — payer mix, referral patterns, one
dominant hospital system. Split at random and the same city lands in train and
test, the model memorises local effects, and your score is inflated.

GroupKFold on city forces the model to generalise to cities it has never seen,
which is the actual deployment condition. The score is lower and it is real.

This is the single most common mistake in student ML projects and it is worth
saying out loud that you avoided it.

### 3. Balance is a constraint, not a term in a loss function

The first optimiser I wrote used a penalty: minimise `travel × (1 + λ × imbalance)`.
It produced alignments with a max/min workload ratio of **27×** — one rep with
almost nothing, another buried — because a large travel saving could always buy
off the penalty.

I replaced it with a hard capacity constraint: every territory must land within
`mean × (1 ± tolerance)` of the average call load, enforced during assignment.
Feasibility first, travel second, lexicographically.

Enforcing only the *upper* bound wasn't enough either. Dense metro territories
filled to the cap while remote ones starved, which is legal under a max-only
constraint and useless in practice. Both bounds are enforced.

**The lesson worth stating:** if a requirement is genuinely non-negotiable,
encode it as a constraint. A penalty term means it's for sale.

---

## How it works, end to end

```
CMS API  →  clean  →  geocode  →  features  →  Stage 1  →  Stage 2  →  optimiser  →  dashboard
                                              panel       expected     territories
                                              (censored)  volume
```

**Clean** (`features.py`). CMS ships everything as strings, blanks meaning
suppressed. One row per prescriber-drug, collapsed to one per NPI. The
`min_count=1` in that groupby is load-bearing — a plain `.sum()` turns an
all-NaN group into `0.0`, silently converting "CMS withheld this" into "no
patients". Nothing would crash and every number would be wrong. There is a test
pinning it.

**Geocode.** Offline, from a bundled gazetteer. No API key, no rate limit, and
deterministic — rerunning reproduces the same territories. Unmatched small
townships are snapped near the state centroid with jitter rather than dropped,
so they stay in the optimisation.

**Stage 1 — panel size.** Gradient boosting on log panel, fitted with the EM
loop above.

**Stage 2 — expected volume.** Predicts the claims a prescriber's profile
implies. `actual − expected` is the engagement gap. Prescribers are decile-ranked
into A+/A/B/C, and each tier maps to a call frequency — that's the workload the
optimiser balances.

**Optimiser.** Capacity-constrained Lloyd iteration. Assign under the workload
cap, move centroids to the workload-weighted centre, repeat. Within a pass,
prescribers are placed in descending order of *regret* — the penalty for missing
their first choice. Someone whose nearest two territories are 5 km and 80 km
apart gets placed first; someone equidistant can wait.

---

## Questions you will be asked

**"Your R² is 0.89 on stage 2 — isn't that suspiciously high?"**
Stage 2 predicts claim volume partly from panel size, and those are strongly
related — more patients, more prescriptions. The high R² is expected and isn't
the interesting output. The *residual* is. I'm using the model to define a
benchmark, not to make a hard prediction problem look easy.

**"Why not just use k-means?"**
K-means optimises compactness and ignores workload entirely. It will hand one
rep all of Cleveland and another six empty counties. Setting tolerance very
loose recovers roughly k-means behaviour, so it's the degenerate case of what
I built.

**"Does the censoring model actually beat a simple guess?"**
Partly, and I report where it doesn't. It beats naive extrapolation by ~17%,
but a plain interval-midpoint guess beats both. When the interval is only 10
units wide there is very little for a model to add. The value of the censoring
work isn't precision inside [1, 10] — it's that 60% of the market stays in the
analysis with a defensible value attached instead of being deleted.

Do not hide this. Volunteering it is stronger than being caught by it, and it
shows you know what your numbers mean.

**"How do you know a call would actually close the engagement gap?"**
I don't. The gap is a peer benchmark, not a causal estimate — it says this
prescriber writes less than similar prescribers, not that a rep visit would fix
that. Establishing causality needs an experiment: randomise call allocation
across matched prescribers and measure the lift. That's the natural next step.

**"What would you do with more time?"**
Contiguity constraints (real territories can't be scattered), drive-time
instead of straight-line distance, a MILP formulation to bound how far the
heuristic is from optimal, and multi-period alignment so territories don't
churn every quarter.

**"What's the weakest part?"**
Geography. Distances are city-centroid to city-centroid, so absolute kilometres
are optimistic. Relative comparisons between alignments still hold, which is
what the frontier is for, but I wouldn't quote the absolute number to a client.

---

## Numbers

**Every figure in this repo's development output came from synthetic data.**
Before you quote anything:

```bash
python scripts/fetch_data.py      # real CMS extract
python scripts/report_metrics.py  # your real numbers
```

Use those. If someone asks where a number came from and the honest answer is
"synthetic test data", you have a problem that is entirely avoidable by
spending three minutes on the two commands above.

---

## Things to be able to point at

If they screen-share and ask you to walk the code:

- `backend/features.py`, the `_nansum` helper — the suppression bug that
  wouldn't crash
- `backend/model.py`, `_fit_censored` — the EM loop
- `backend/model.py`, `_censoring_recovery_test` — how you validated something
  with no ground truth
- `backend/optimizer.py`, `_capacitated_assign` — the two-phase assignment and
  why both bounds matter
- `tests/test_pipeline.py::test_tighter_tolerance_costs_travel` — a test that
  asserts the trade-off actually exists

---

## Honest framing of your own contribution

You built this quickly and with heavy AI assistance. That is fine and normal —
ZS's own job description lists comfort with AI-assisted development as a
requirement. What is not fine is being unable to explain your own project.

If asked directly how you built it, say you used AI tooling to accelerate it,
then demonstrate that you understand the decisions. The understanding is what
they're testing; the typing was never the valuable part.

The fastest way to make that true: change something. Swap the brand to Xarelto
or the state to Pennsylvania and rerun. Break the `min_count=1` and watch the
suppression test fail. Set tolerance to 2% and 40% and explain the frontier
that comes out. An hour of that and the project is genuinely yours.
