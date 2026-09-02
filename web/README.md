# CreditLens — web showcase + live decision API

A Next.js static site walking the full pipeline with the real generated numbers,
plus a Vercel Python serverless function (`api/decision.py`) that reproduces
`creditlens.api.main`'s decision exactly.

## Deploy to Vercel

1. Push the repo to GitHub (already done: `github.com/dariyaDeepanshu/CREDITLENS`).
2. In Vercel: **Add New → Project → import the repo**.
3. Set **Root Directory** to `web`. Framework preset auto-detects as **Next.js**.
4. Deploy. Vercel builds the Next site and picks up `api/decision.py` as a Python
   function automatically (`requirements.txt` + `vercel.json` are in `web/`).

No environment variables. The model artefacts are committed under
`api/model_bundle/` (~4 MB) so the build is self-contained.

Or from the CLI:

```bash
cd web
npx vercel        # first run links/creates the project — pick "web" as root
npx vercel --prod
```

## What's deployed

| Path | What it is |
|---|---|
| `/` | static showcase (SSG) — one page, sections for every pipeline stage + interactive charts |
| `/api/decision?sk_id_curr=NNN` | live decision: LightGBM booster → Platt sigmoid → cost-optimal threshold → top-3 `pred_contrib` reason codes. `numpy` + `lightgbm` only. |

`/api/decision` covers the 1,500 sampled test-split applicants in
`api/model_bundle/applicants.json`; the site's demo picker uses a 60-applicant
shortlist baked into `data/gallery.json` (works even if the function is cold or
unavailable).

## Regenerating the data bundle

Everything under `web/data/` and `web/api/model_bundle/` is generated from a
completed pipeline run:

```bash
# from the repo root, with the Python env active
python scripts/run_pipeline.py          # produces reports/models + reports/tables
python scripts/export_web_bundle.py     # writes web/data + web/api/model_bundle
```

The exporter asserts the numpy serving path is bit-identical to the training
pipeline's `predict_proba` before writing anything.

## Local development

```bash
cd web
npm install
npm run dev      # http://localhost:3000
```

`npm run dev` serves the static site; `/api/decision` only runs on Vercel (it's a
Python function, not a Next route), so locally the demo falls back to the baked
shortlist results.

> Note: `next build` can fail on some non-NTFS Windows drives with
> `EISDIR ... readlink` — a local filesystem quirk, not a code issue. Vercel
> builds on Linux and is unaffected; to build locally, use an NTFS path.
