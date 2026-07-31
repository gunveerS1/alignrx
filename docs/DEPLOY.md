# Deploying AlignRx

You need to do these steps yourself — they involve creating accounts and
authorising access, which nobody should do on your behalf.

Budget 20 minutes.

---

## Step 0 — get it on GitHub first

```bash
cd alignrx
git init
git add .
git commit -m "AlignRx: territory alignment on CMS Part D data"
```

Create an empty repo at <https://github.com/new> (name it `alignrx`, public,
**no** README/gitignore — you already have both), then:

```bash
git remote add origin https://github.com/<your-username>/alignrx.git
git branch -M main
git push -u origin main
```

Before pushing, run `pytest -q` one more time. A repo whose tests fail on
clone is worse than no repo.

---

## Step 1 — deploy on Render (free)

Render is the least fiddly option for a Dockerised Python app, and
`render.yaml` is already in the repo.

1. Sign up at <https://render.com> with your GitHub account.
2. **New → Web Service**, then connect the `alignrx` repo.
3. Render reads `render.yaml` and pre-fills everything. Confirm:
   - Runtime **Docker**
   - Plan **Free**
   - Health check path `/api/health`
4. **Create Web Service**. First build takes 5–10 minutes.

You get a URL like `https://alignrx.onrender.com`.

### Two things about the free tier

**It sleeps.** After 15 minutes idle the instance spins down, and the next
request takes ~50 seconds to wake it. If a recruiter opens your link cold, they
wait. Open the URL yourself 5 minutes before any interview.

**No persistent disk.** The container has no CMS extract baked in, so it falls
back to synthetic data and shows an amber banner. Fix it with Step 2.

---

## Step 2 — ship real data (do not skip this)

An amber "synthetic data" banner on a live demo undoes the whole point. Two
options:

### Option A — bake the extract into the image (simplest)

```bash
python scripts/fetch_data.py --brand Eliquis --state OH
```

That writes `data/cms_eliquis_oh.json` (~6 MB). It is gitignored by default
because it is reproducible, but for a demo you want it committed:

```bash
git add -f data/cms_eliquis_oh.json
git commit -m "Commit CMS extract for deployment"
git push
```

Then in `Dockerfile`, add below the existing `COPY data/...` line:

```dockerfile
COPY data/cms_eliquis_oh.json ./data/
```

And in Render's dashboard set `ALIGNRX_ALLOW_SYNTHETIC` to `0`, so the app
fails loudly rather than quietly serving fake numbers.

6 MB in a repo is fine. GitHub warns above 50 MB.

### Option B — fetch on boot

Leave the repo clean and let the container download on first start. Costs
1–3 minutes of extra cold start on top of the wake-up delay. Slower for
visitors; cleaner repo. Option A is the better trade for a demo link.

---

## Step 3 — check it actually works

```bash
curl https://<your-app>.onrender.com/api/health
curl https://<your-app>.onrender.com/api/dataset | grep is_real_data
```

`is_real_data` must be `true`. Then open the URL and confirm:

- badge is green and says **Real CMS data**, not amber
- map renders with coloured territories
- moving either slider re-runs the alignment
- the frontier chart has points on it
- the target table is populated

---

## Step 4 — record the real numbers

Everything quoted so far in this repo came from synthetic data. Once real data
is live, get your actual figures:

```bash
python scripts/report_metrics.py
```

That prints the numbers to put on your resume. Use those. Do not reuse any
figure from the development output.

---

## Cheaper alternatives

- **Railway** (<https://railway.app>) — no sleep on the trial credit, same
  Dockerfile.
- **Fly.io** — `fly launch` detects the Dockerfile; free tier does not sleep.
- **Hugging Face Spaces** — free, no sleep, but you'd rewrite the frontend as
  Gradio. Not worth it here.

If you expect a recruiter to click the link, the sleep behaviour is the single
biggest downside of Render's free tier. Railway is worth the 10 minutes.
