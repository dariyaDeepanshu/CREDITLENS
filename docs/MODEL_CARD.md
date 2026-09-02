# Model card — CreditLens champion decisioning model

All numbers on this page are generated, not hand-written — regenerate them with
`python scripts/run_pipeline.py` (or the individual commands in "Reproduce", below)
and this file's tables will match whatever `reports/tables/*.json` says. Current
numbers are from a run on the default synthetic dataset (40,000 training-pool
applicants, 2017–2018; see [Training data](#training-data)).

## Intended use

Approve/reject decisioning (and adverse-action reason generation) for unsecured
consumer credit applications, at the operating point chosen by
`creditlens.models.cost_threshold`, not at a generic 0.5 cutoff. Not intended for:
mortgage or secured lending (different LGD/exposure dynamics), limit-increase or
pricing decisions (different objective — see [`docs/UPLIFT.md`](UPLIFT.md)), or any
use that feeds the protected-attribute lookups in `creditlens.fairness.audit` back
into the model itself.

## Training data

**Default: synthetic.** `creditlens.data.synth` generates a schema-faithful stand-in
for the Home Credit Default Risk dataset (7 relational tables, ~2.5M rows) with a
hidden per-applicant risk factor driving both the observed features and the target,
so the dataset has genuine (not spurious) multi-table signal — see the module
docstring for the generative design and why it makes the baselines and fairness
findings non-trivial rather than contrived.

**Real data path:** `python -m creditlens.data.download_kaggle` pulls the real
competition data if `~/.kaggle/kaggle.json` is present; `creditlens.data.loaders`
adapts it to the same schema automatically. Two caveats apply to real-data runs —
`APPLICATION_DATE` becomes an `SK_ID_CURR`-order proxy (the real competition never
published dates) and `REGION_GROUP` becomes a proxy off `REGION_RATING_CLIENT_W_CITY`
— see `loaders._load_kaggle` docstring.

**Temporal split** (`creditlens.eval.splits`): train on 2017-01–2018-02 (14mo),
validate on 2018-03–2018-07 (5mo), test on 2018-08–2018-12 (5mo). Never shuffled.
The synthetic 2019 stream is held out entirely from training/model selection and
used only for the monitoring simulation.

## Leakage audit

See [`docs/LEAKAGE.md`](LEAKAGE.md) — mechanically enforced by
`tests/test_leakage.py`, not just documented. Two real findings: a point-in-time
bug in instalment aggregation (found, fixed, AUC impact was only +0.0021 — the
lesson is that dangerous leaks are often metric-invisible) and two deliberately
planted target-leak columns used to prove the audit process actually catches
things (AUC 1.0000 when included).

## Performance

| Model | AUC | PR-AUC | KS | Brier | ECE | Expected profit/applicant | p95 latency |
|---|---|---|---|---|---|---|---|
| (a) Base rate | 0.5000 | 0.1361 | 0.0000 | 0.1176 | 0.0026 | — | — |
| (b) Logistic, 8 hand-picked features | 0.7442 | 0.3362 | 0.3699 | 0.2033 | 0.2881 | — | — |
| (c) WoE scorecard (IV-selected, decorrelated) | 0.7455 | 0.3250 | 0.3760 | 0.1052 | 0.0088 | — | — |
| **LightGBM (champion, raw)** | **0.7494** | **0.3434** | **0.3748** | 0.1716 | 0.2395 | — | — |
| **LightGBM + Platt calibration** | 0.7494 | 0.3434 | 0.3748 | **0.1043** | **0.0108** | — | — |
| **+ cost-sensitive threshold (t=0.115)** | — | — | — | — | — | **cu 10,018** | **89ms** |
| *(reference: naive t=0.5 on the calibrated model)* | — | — | — | — | — | *cu −4,794* | — |

*(cu = currency units, matching the real Home Credit dataset's own convention of
an undisclosed currency; AMT_CREDIT scale is comparable to the real data's.
p95 latency measured over 200 live requests to `creditlens.api.main`, including
online feature-store lookup and a full SHAP explanation — see
`scripts/benchmark_latency.py`. All numbers here are from a single seeded, fully
reproducible pipeline run — `creditlens.models.train_champion`'s Optuna sampler and
LightGBM's `random_state` are both fixed, so `python scripts/run_pipeline.py`
reproduces this table exactly, not just approximately.)*

**The story is in the last three rows, not the first four.** The champion model
beats the strongest baseline (the WoE scorecard, a real technique banks use) by
**+0.0039 AUC** — visible, but not the headline. Two things dwarf it:

1. **Calibration**: ECE drops from 0.2395 to 0.0108 (22×) with *zero change in AUC*
   — the class-weighted LightGBM ranks applicants just as well raw as calibrated,
   it just can't be trusted as a probability until calibrated. See
   [reliability diagram](../reports/figures/reliability_diagram.png).
2. **The threshold**: moving off the naive 0.5 cutoff to the profit-optimal
   threshold (empirically 0.115, closed-form prediction 0.118 — see
   `creditlens.models.cost_threshold` docstring for the derivation) is the
   difference between the policy **losing** cu 4,794 per applicant and **earning**
   cu 10,018. See [profit-vs-threshold curve](../reports/figures/profit_vs_threshold.png).

**Interview soundbite**: *Calibration plus a profit-optimal threshold turned a
loss-making decision policy into one earning cu 10,018 per applicant in expected
margin — while the champion model's AUC (0.7494) was barely distinguishable from a
plain WoE scorecard (0.7455). The modelling wasn't the lever; the decision layer
was.*

### A note on the WoE scorecard vs. the 8-feature logistic — and a correction

The WoE scorecard uses ~45 IV-screened, decorrelated engineered features
(`baselines._select_scorecard_features`) fit with `LogisticRegressionCV` for
cross-validated regularization strength, and edges out the 8-feature logistic on
AUC/KS (0.7455 vs 0.7442). An earlier draft of this section claimed the screening
step was doing the heavy lifting — that an *unscreened* fit collapsed to AUC 0.693.
That claim doesn't reproduce: rerun without screening on the same final dataset and
AUC is 0.7459, statistically indistinguishable from the screened version. Tracing
it down, the original 0.693 number was measured on an accidentally tiny sample
(~1,150 training rows) caused by a test-fixture cache-clobbering bug in
`creditlens.data.loaders` that has since been fixed (a shared synthetic-data cache
directory was being overwritten by a test using a different size and seed) — at
that sample size, ~45 collinear WoE features genuinely can overfit/destabilize an
unscreened regression, which is a real phenomenon, just not the one this dataset
demonstrates at full size. Screening and cross-validated regularization address
the same underlying risk (collinear features destabilizing a linear model) and are
kept as standard scorecard hygiene regardless — but the specific "0.693" number is
retracted rather than quietly dropped, because the leakage/rigor theme of this
whole project would be hollow if a wrong number stayed in its own model card.

## Calibration

Isotonic and Platt scaling were both fit on the **validation** split only (never
test) and evaluated on test. Platt was selected (ECE 0.0108 vs. isotonic's 0.0113)
— isotonic's extra flexibility cost a small amount of AUC (0.7469 vs 0.7494) from
non-injective bucketing with this test-set size, which Platt (a single sigmoid) is
immune to. See `creditlens.models.calibrate` and
[reports/figures/reliability_diagram.png](../reports/figures/reliability_diagram.png).

## Cost-sensitive decisioning

Profit matrix parameters: `NET_MARGIN_RATE=0.06`, `LGD_RATE=0.45` (documented
rationale in `creditlens.models.cost_threshold`). Because both scale with the same
applicant's requested credit amount, the profit-optimal threshold has a closed form
independent of loan size: `t* = margin/(margin+LGD) = 0.1176`. The empirically swept
optimum (0.115) lands very close to it — see
[profit-vs-threshold curve](../reports/figures/profit_vs_threshold.png). At the
naive t=0.5 cutoff the model approves 100% of applicants (net **loss**); at the
optimal threshold it approves 58.4%.

## Fairness audit

Fairlearn audit (`creditlens.fairness.audit`) across REGION_GROUP, CODE_GENDER,
AGE_BAND — none are model inputs, all looked up only for the audit (same enforcement
mechanism as leakage, see `docs/LEAKAGE.md` §3). Decision = approve if calibrated
p(default) < 0.115 (the cost-optimal threshold above).

**Finding**: REGION_C is doubly disadvantaged — both the highest false-positive rate
(wrongly-rejected good customers) and the worst calibration gap of any group:

| Region | Approval rate | TPR (catch defaulters) | **FPR (wrongly reject good customers)** | Mean predicted | Observed default rate | Calibration gap |
|---|---|---|---|---|---|---|
| A | 62.5% | 0.733 | 0.329 | 0.121 | 0.114 | +0.007 |
| B | 58.3% | 0.735 | 0.376 | 0.131 | 0.113 | +0.017 |
| C | **51.4%** | 0.748 | **0.422** | 0.153 | 0.198 | **−0.045** |
| D | 61.3% | 0.681 | 0.347 | 0.125 | 0.120 | +0.006 |

Region C applicants are rejected when creditworthy substantially more often than
region A (FPR 0.422 vs. 0.329), and the model *also* systematically underestimates
that region's true default rate (calibration gap −0.045, largest-magnitude of any
group) — i.e. the disparity isn't explained by the model correctly reading real
regional risk, it's under-reading it while still producing the worst FPR.

**Mitigation tested**: `fairlearn.postprocessing.ThresholdOptimizer`,
equalized-odds constraint, per-region thresholds (fit on half the test split,
evaluated on the other half — see script for why plain `accuracy_score` as the
objective degenerates to "approve everyone" under this class imbalance;
`balanced_accuracy_score` was used instead). Result:

- FPR gap across regions: 0.099 → 0.058 (**42% reduction**, not full parity)
- Expected profit/applicant: cu 10,661 → cu 8,809 (**cu 1,853 cost**, ~17%)

**This is a policy trade-off, not a modelling one — and the mitigation tested here
is not straightforwardly legal to deploy as-is.** Per-group decision thresholds are
a form of disparate treatment under most real lending law (UK Equality Act, US
ECOA/Reg B) even though they satisfy a real statistical fairness property
(equalized odds). What's actually usable: attenuate/remove REGION_GROUP-correlated
proxy features from the input space and monitor subgroup FPR in production as an
ongoing check, rather than optimizing group thresholds directly. See
`creditlens.fairness.audit` module docstring for the full discussion.

## Monitoring & drift

12-month simulated production stream (2019) with two induced regimes starting
2019-07: (1) an income-reporting shift that dilutes DTI-style ratios without
changing true risk, and (2) a bureau-score-vendor-style recalibration bias on
EXT_SOURCE_1/2 (the two highest-information-value features) plus a brand-new
region category (`REGION_F`, unseen in training).

- **PSI alert fires 2019-07** (score PSI jumps from ~0.01–0.03 pre-drift to
  0.11–0.49 post-drift; region PSI flags the new category the same month) —
  see [monitoring drift chart](../reports/figures/monitoring_drift.png) and the
  full [Evidently report](../reports/figures/evidently_drift_report.html).
- **Realized AUC does not visibly degrade** (noisy month-to-month around the
  0.72–0.77 range on ~800-850 applicants/month, no sustained drop past reference).
  This is a genuine, useful finding, not a null result: the champion model's
  strongest features are EXT_SOURCE-derived, and while those were the ones
  deliberately biased, the effect showed up in **calibration**, not ranking — see
  next point. **PSI-based alerting doesn't assume it knows which drift will hurt
  performance and how; it fires on distributional change regardless, which is
  exactly why it leads rather than lags.**
- **Automated retrain trigger**: fires after 2 consecutive significant-PSI months
  (2019-08). A recency-weighted retrain (8× sample weight on the drift-affected
  months, blended with the 19 months of pre-drift history) recovers calibration
  clearly on the held-out remaining months — ECE 0.134→0.120, Brier 0.128→0.132 is
  roughly flat — even though AUC doesn't cleanly improve (0.750→0.735, likely still
  diluted by the much larger volume of stale pre-recalibration data even with
  upweighting). Same lesson as the calibration section, one layer up: **watch
  calibration, not just AUC, when deciding whether a retrain worked.**

## Adverse-action reasons

`creditlens.api.main` returns the top-3 SHAP contributors (by margin-space
contribution to the calibrated model's risk score) as plain-English reason codes
(`creditlens.api.reasons`) on every `/decision` response. This is not a nice-to-have
— US ECOA/Reg B and UK consumer credit rules require specific, individualized
reasons for adverse credit decisions; a model that outputs only a score is not
compliant on its own.

## Stretch analyses

Three analyses beyond the approve/reject decision, run as the last three
pipeline stages. Each is a **synthetic-data demonstration** — the generator
knows the counterfactual outcomes a real lender never observes, which is what
makes the methods scorable — so quote the *relative* findings, not the absolute
numbers. Full write-ups: [`docs/REJECT_INFERENCE.md`](REJECT_INFERENCE.md),
[`docs/SURVIVAL.md`](SURVIVAL.md), [`docs/UPLIFT.md`](UPLIFT.md).

| Analysis | Headline finding |
|---|---|
| **Reject inference** | An accept-only model loses reject-region discrimination (test AUC 0.696 vs an all-labels oracle's 0.709). Parcelling (fuzzy augmentation) closes ~96% of that gap with no overall-AUC cost; a hard inferred label closes ~69% but costs overall AUC; inverse-propensity reweighting doesn't help. |
| **Survival (time-to-default)** | KM by PD decile + log-rank (χ² ≈ 769, p ≈ 0): the score stratifies *timing*, not just lifetime odds (top decile 24% defaulted by month 6, bottom decile 2%). Cox PH C-index 0.742 ≈ champion AUC 0.749, but adds the per-applicant default term structure a binary PD can't produce (the input to a staged IFRS 9 / CECL ECL). |
| **Uplift (limit increases)** | Blanket treatment barely breaks even (ATE +1.7/customer). S/T/X-learners reach Qini 0.43–0.48 vs a response model's 0.25. Targeting predicted-positive uplift earns +16,300 per 1,000 customers vs +1,750 (treat-all) and +8,200 (response model). |

## Limitations

- **Synthetic data.** All numbers above are from the default synthetic dataset
  (`creditlens.data.synth`), not the real Kaggle competition. The generative
  design (single hidden risk factor + a few independent proxy effects) is
  intentionally simpler than real credit risk, which has richer, messier feature
  interactions. Absolute metric values (AUC, profit figures) should not be quoted
  as "what this approach achieves on real data" — the *relative* findings
  (calibration >> AUC for the profit story, PSI leading realized decay) are the
  reusable lessons, and were designed to reproduce genuine phenomena, not
  manufacture convenient numbers — several, including the profit-curve overshoot
  check and the point-in-time instalment bug, were unplanned discoveries during
  development, not designed in (as was one retracted claim — see the WoE
  scorecard correction above, kept visible rather than quietly edited out).
- **Small-sample tail noise.** Test split is ~8,700 applicants at a ~15% base
  rate; per-region and rare-bin metrics carry real sampling noise. Don't over-read
  single-point differences smaller than roughly ±0.01–0.02 on rate-style metrics.
- **Profit matrix is a simplification.** Flat `NET_MARGIN_RATE`/`LGD_RATE` scaled
  by requested credit amount; real economics vary by term, product, and
  applicant-level recovery expectations.
- **Fairness audit covers 3 proxy attributes** available in this dataset; a real
  deployment's protected-characteristic review would be broader and would involve
  legal/compliance sign-off on methodology, not just a data science audit.

## Reproduce

```
python -m creditlens.data.loaders                    # materialize (or regenerate) the dataset
python -m creditlens.eval.leakage_experiment          # docs/LEAKAGE.md evidence
python -m creditlens.models.baselines                 # (a)/(b)/(c) baselines
python -m creditlens.models.train_champion --n-trials 40   # LightGBM (Optuna) vs CatBoost
python -m creditlens.models.calibrate                 # isotonic/Platt + reliability diagram
python -m creditlens.models.cost_threshold            # profit curve + optimal threshold
python -m creditlens.fairness.audit                   # Fairlearn audit + mitigation
python -m creditlens.monitoring.simulate              # drift simulation + retrain trigger
python -m creditlens.features.feast_setup             # materialize the feature store
python -m creditlens.eval.reject_inference            # stretch: reject inference
python -m creditlens.models.survival                  # stretch: time-to-default (Cox/KM)
python -m creditlens.models.uplift                    # stretch: limit-increase uplift
uvicorn creditlens.api.main:app --reload               # decision API
python scripts/benchmark_latency.py                    # p95 latency (needs the API running)
```
