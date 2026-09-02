import { Nav, Section, Stat } from "@/components/site";
import {
  BaselineChart,
  DriftChart,
  FairnessChart,
  ProfitChart,
  RejectChart,
  ReliabilityChart,
  SurvivalChart,
  UpliftChart,
} from "@/components/charts";
import { DecisionDemo } from "@/components/DecisionDemo";

import baselines from "@/data/baseline_metrics.json";
import champion from "@/data/champion.json";
import cost from "@/data/cost_threshold.json";
import fairness from "@/data/fairness_audit.json";
import monitoring from "@/data/monitoring_summary.json";
import monthly from "@/data/monitoring_monthly.json";
import profitCurve from "@/data/profit_curve.json";
import reliability from "@/data/reliability.json";
import reject from "@/data/reject_inference.json";
import survival from "@/data/survival.json";
import uplift from "@/data/uplift.json";
import latency from "@/data/api_latency.json";
import gallery from "@/data/gallery.json";

const GH = "https://github.com/dariyaDeepanshu/CREDITLENS";
const cu = (n: number) => `${n < 0 ? "−" : ""}cu ${Math.abs(Math.round(n)).toLocaleString()}`;

export default function Page() {
  const modelBars = [
    { model: "Base rate", auc: baselines.a_base_rate.auc, kind: "baseline" },
    { model: "Logistic, 8 features", auc: baselines.b_logistic_8.auc, kind: "baseline" },
    { model: "WoE scorecard", auc: baselines.c_woe_scorecard.auc, kind: "baseline" },
    { model: "LightGBM (champion)", auc: champion.lightgbm.auc, kind: "champion" },
  ];

  const fairnessRows = (fairness.baseline.REGION_GROUP as any[]).map((r) => ({
    region: r.REGION_GROUP,
    fpr: r.fpr_reject_given_good,
    calib_gap: r.calibration_gap,
  }));

  const km = survival.km_by_pd_decile as Record<string, any>;
  const keys = Object.keys(km).sort((a, b) => +a - +b);
  const lo = km[keys[0]].cif_at_horizon;
  const mid = km[keys[Math.floor(keys.length / 2)]].cif_at_horizon;
  const hi = km[keys[keys.length - 1]].cif_at_horizon;
  const termStructure = [6, 12, 18, 24].map((m) => ({
    month: m,
    low: lo[String(m)],
    mid: mid[String(m)],
    high: hi[String(m)],
  }));

  const rejectBars = [
    { method: "accept-only", auc: reject.reject_region.accept_only.auc },
    { method: "reweighting", auc: reject.reject_region.reweighting.auc },
    { method: "hard cutoff", auc: reject.reject_region.hard_cutoff.auc },
    { method: "parcelling", auc: reject.reject_region.parcelling.auc },
  ];

  const p = uplift.policy_incremental_per_1000;
  const upliftBars = [
    { policy: "treat none", value: p.treat_none, kind: "ref" },
    { policy: "treat all", value: p.treat_all, kind: "ref" },
    { policy: "response model (top 50%)", value: p.response_model_top50pct, kind: "ref" },
    { policy: "uplift model (effect > 0)", value: p.uplift_s_learner_positive, kind: "uplift" },
    { policy: "oracle (true effect > 0)", value: p.oracle_positive_true_cate, kind: "oracle" },
  ];

  const naiveProfit = cost["naive_0.5_threshold_expected_profit_per_applicant"];
  const optProfit = cost.empirical_optimal_expected_profit_per_applicant;

  return (
    <>
      <Nav />
      <main id="top">
        {/* hero */}
        <section className="section" style={{ paddingTop: 72 }}>
          <div className="wrap">
            <div className="kicker">Portfolio project · synthetic Home Credit-style data</div>
            <h1 style={{ fontSize: "clamp(2rem, 5vw, 3rem)", margin: "0 0 .3em", maxWidth: "18ch" }}>
              Cost-sensitive credit-risk decisioning
            </h1>
            <p className="lede" style={{ fontSize: "1.15rem", maxWidth: "60ch" }}>
              A loan-default platform that doesn&apos;t optimise AUC. It optimises expected profit per applicant,
              calibrates its probabilities, audits itself for disparate impact, detects drift, and explains every
              decision. This page walks the full pipeline with the real generated numbers and a live decision API.
            </p>
            <div style={{ display: "flex", gap: 12, flexWrap: "wrap", marginTop: 8 }}>
              <a className="btn primary" href="#demo">
                Try the decision API
              </a>
              <a className="btn" href={GH} target="_blank" rel="noreferrer">
                Source on GitHub ↗
              </a>
              <a className="btn" href={`${GH}/blob/master/docs/MODEL_CARD.md`} target="_blank" rel="noreferrer">
                Model card ↗
              </a>
            </div>
          </div>
        </section>

        <Section
          id="result"
          kicker="The headline"
          title="The decision layer was the lever, not the model"
          lede="The champion beats the strongest baseline by only +0.0039 AUC. Calibrating the probabilities and choosing a profit-optimal threshold instead of 0.5 is what turns the policy from loss-making to profitable."
        >
          <div className="grid cols-3">
            <Stat
              label="Champion AUC vs. WoE scorecard"
              value={`+${(champion.lightgbm.auc - baselines.c_woe_scorecard.auc).toFixed(4)}`}
              sub={`${champion.lightgbm.auc.toFixed(4)} vs ${baselines.c_woe_scorecard.auc.toFixed(4)} — barely distinguishable`}
            />
            <Stat
              label="Calibration error (ECE), raw → Platt"
              value={`${champion.calibration.raw.ece.toFixed(3)} → ${champion.calibration.platt.ece.toFixed(3)}`}
              sub="22× better, with zero change in AUC"
            />
            <Stat
              label="Expected profit / applicant"
              value={`${cu(naiveProfit)} → ${cu(optProfit)}`}
              tone="pos"
              sub={`naive t=0.5 vs cost-optimal t=${cost.empirical_optimal_threshold}`}
            />
          </div>
          <p className="muted" style={{ marginTop: 20, fontSize: ".92rem", maxWidth: "72ch" }}>
            <strong>Interview soundbite:</strong> calibration plus a profit-optimal threshold turned a loss-making
            decision policy into one earning {cu(optProfit)} per applicant in expected margin — while the champion&apos;s
            AUC ({champion.lightgbm.auc.toFixed(4)}) was barely distinguishable from a plain WoE scorecard (
            {baselines.c_woe_scorecard.auc.toFixed(4)}).
          </p>
        </Section>

        <Section
          id="pipeline"
          kicker="Architecture"
          title="One feature pipeline, seven stages, a decision at the end"
          lede="Every stage is a runnable module; scripts/run_pipeline.py chains them. Numbers regenerate; the docs are generated from the run."
        >
          <div className="scroll-x">
            <div style={{ display: "flex", gap: 10, minWidth: 720, fontSize: ".85rem" }}>
              {[
                ["Raw tables", "7 relational tables, ~2.5M rows (synthetic, schema-faithful)"],
                ["Features", "DuckDB point-in-time windowed aggregation over Polars/Arrow"],
                ["Feature store", "Feast — offline for training, online SQLite for serving; skew-tested in CI"],
                ["Models", "base rate → logistic-8 → WoE scorecard → LightGBM/CatBoost (Optuna, MLflow)"],
                ["Calibration", "isotonic / Platt, fit on validation only"],
                ["Cost threshold", "profit matrix, closed-form t* + empirical sweep"],
                ["Decision API", "FastAPI + SHAP top-3 adverse-action reason codes"],
                ["Monitoring", "PSI/KS drift, simulated production stream, retrain trigger"],
              ].map(([h, d], i) => (
                <div key={i} className="card" style={{ flex: 1, padding: 14 }}>
                  <div style={{ fontWeight: 620, marginBottom: 4 }}>
                    {i + 1}. {h}
                  </div>
                  <div className="muted" style={{ fontSize: ".8rem" }}>
                    {d}
                  </div>
                </div>
              ))}
            </div>
          </div>
          <p className="muted" style={{ marginTop: 16, fontSize: ".88rem" }}>
            Tracking: MLflow · Tuning: Optuna · Fairness: Fairlearn · Explainability: SHAP · Feature store: Feast · CI:
            GitHub Actions.
          </p>
        </Section>

        <Section
          id="leakage"
          kicker="Rigor"
          title="A leakage audit with real findings — enforced in CI"
          lede="A disallowed column reaching the model fails the build, not just the doc (tests/test_leakage.py). A temporal split, never a random one."
        >
          <div className="scroll-x">
            <table className="data">
              <thead>
                <tr>
                  <th>Variant</th>
                  <th>Test AUC</th>
                  <th>Δ vs. clean</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Clean (point-in-time correct, no leaky columns)</td>
                  <td>0.7408</td>
                  <td>—</td>
                </tr>
                <tr>
                  <td>Point-in-time bug (future instalments included)</td>
                  <td>0.7429</td>
                  <td>+0.0021</td>
                </tr>
                <tr className="hl">
                  <td>Target leak (LEAKY_* columns included)</td>
                  <td>1.0000</td>
                  <td>+0.2592</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p className="muted" style={{ marginTop: 14, fontSize: ".9rem", maxWidth: "72ch" }}>
            The point-in-time bug&apos;s AUC impact is tiny (+0.0021) — that is the lesson, not a caveat: dangerous
            leaks are often metric-invisible. The only reliable guard is structural — assert the invariant on the data.
            A planted target leak, by contrast, hits <em>exactly</em> 1.0000, which is itself the tell.
          </p>
        </Section>

        <Section
          id="models"
          kicker="Models"
          title="Three baselines that mean something"
          lede={`Base rate, an 8-feature logistic, and a WoE + logistic scorecard with IV screening and correlation pruning — the technique banks actually use. The champion is a ${champion.n_features}-feature LightGBM (Optuna-tuned) that edged out CatBoost on validation AUC.`}
        >
          <BaselineChart data={modelBars} />
        </Section>

        <Section
          id="calibration"
          kicker="Calibration"
          title="Ranking was fine; the probabilities were not"
          lede="The class-weighted booster ranks applicants well raw, but predict_proba is pushed away from the base rate. Isotonic and Platt were both fit on validation only; Platt was selected."
        >
          <div className="grid cols-3" style={{ marginBottom: 16 }}>
            <Stat label="AUC (raw → calibrated)" value={`${champion.calibration.raw.auc.toFixed(3)} → ${champion.calibration.platt.auc.toFixed(3)}`} sub="unchanged — calibration is monotone" />
            <Stat label="Brier score" value={`${champion.calibration.raw.brier.toFixed(3)} → ${champion.calibration.platt.brier.toFixed(3)}`} />
            <Stat label="Expected calibration error" value={`${champion.calibration.raw.ece.toFixed(3)} → ${champion.calibration.platt.ece.toFixed(3)}`} tone="pos" />
          </div>
          <ReliabilityChart data={reliability as any} />
        </Section>

        <Section
          id="threshold"
          kicker="Decision layer"
          title="A cost-sensitive threshold, not 0.5"
          lede={`Profit matrix: net margin ${cost.net_margin_rate}, LGD ${cost.lgd_rate}, both scaling with requested credit. That gives a closed-form profit-optimal threshold independent of loan size: t* = margin/(margin+LGD) ≈ ${cost.analytic_optimal_threshold.toFixed(3)}.`}
        >
          <div className="grid cols-3" style={{ marginBottom: 16 }}>
            <Stat label="Profit / applicant at t = 0.5" value={cu(naiveProfit)} tone="neg" sub={`approves ${(cost["naive_0.5_threshold_approval_rate"] * 100).toFixed(0)}%`} />
            <Stat label={`Profit / applicant at t = ${cost.empirical_optimal_threshold}`} value={cu(optProfit)} tone="pos" sub={`approves ${(cost.empirical_optimal_approval_rate * 100).toFixed(1)}%`} />
            <Stat label="Uplift vs. naive 0.5" value={cu(cost["uplift_vs_naive_0.5_per_applicant"])} tone="pos" sub="per applicant, expected margin" />
          </div>
          <ProfitChart
            data={(profitCurve as any[]).map((d) => ({ threshold: d.threshold, expected_profit_per_applicant: d.expected_profit_per_applicant }))}
            optimal={cost.empirical_optimal_threshold}
          />
        </Section>

        <Section
          id="fairness"
          kicker="Fairness"
          title="A real Fairlearn audit, one mitigation, its actual cost"
          lede="REGION_GROUP, CODE_GENDER, AGE_BAND are audited but never model inputs. FPR parity is the metric with the social stakes: the rate at which creditworthy applicants in a group are wrongly turned away."
        >
          <FairnessChart data={fairnessRows} />
          <p className="muted" style={{ marginTop: 14, fontSize: ".9rem", maxWidth: "72ch" }}>
            Mitigation tested: a Fairlearn <code>ThresholdOptimizer</code> with an equalized-odds constraint cut the
            cross-region FPR gap 0.099 → 0.058 at a cost of ~cu 1,853 profit per applicant. But per-group decision
            thresholds are a form of disparate treatment under most lending law — the deployable path is
            proxy-feature attenuation plus subgroup FPR monitoring, not group-specific thresholds.
          </p>
        </Section>

        <Section
          id="monitoring"
          kicker="Monitoring"
          title="Drift detection that actually simulates drift"
          lede={`A 12-month synthetic 2019 production stream with an income-reporting shift, a bureau-score recalibration, and a brand-new region. PSI/KS detection, and an automated retrain trigger.`}
        >
          <DriftChart data={monthly as any[]} />
          <p className="muted" style={{ marginTop: 14, fontSize: ".9rem", maxWidth: "72ch" }}>
            PSI alert fires {monitoring.first_alert_month}; realized AUC never visibly degrades (
            {monitoring.first_degraded_month == null ? "no sustained drop past reference" : `first drop ${monitoring.first_degraded_month}`}). The
            drift landed in <em>calibration</em>, not ranking — which is exactly why distributional alerting leads
            rather than lags. A recency-weighted retrain (8× weight on the drift-affected months) recovers calibration
            on the held-out months.
          </p>
        </Section>

        <Section
          id="stretch"
          kicker="Stretch analyses"
          title="Beyond the approve/reject decision"
          lede="Three analyses that use the one thing a real lender never has — the counterfactual outcomes the synthetic generator knows. Quote the relative findings, not the absolute numbers."
        >
          <div className="grid" style={{ gap: 22 }}>
            <RejectChart
              data={rejectBars}
              acceptOnly={reject.reject_region.accept_only.auc}
              oracle={reject.reject_region.oracle.auc}
            />
            <SurvivalChart data={termStructure} />
            <UpliftChart data={upliftBars} />
          </div>
          <p className="muted" style={{ marginTop: 16, fontSize: ".88rem" }}>
            Write-ups:{" "}
            <a href={`${GH}/blob/master/docs/REJECT_INFERENCE.md`}>reject inference</a> ·{" "}
            <a href={`${GH}/blob/master/docs/SURVIVAL.md`}>survival analysis</a> ·{" "}
            <a href={`${GH}/blob/master/docs/UPLIFT.md`}>uplift modelling</a>
          </p>
        </Section>

        <Section
          id="demo"
          kicker="Live"
          title="The decision API"
          lede={
            <>
              A Vercel Python function reproducing <code>creditlens.api.main</code> exactly — LightGBM booster → Platt
              sigmoid → cost-optimal threshold → top-3 <code>pred_contrib</code> reason codes — over a sample of the
              held-out test split. p95 latency in the real service:{" "}
              {typeof (latency as any).p95_ms === "number" ? `${Math.round((latency as any).p95_ms)}ms` : "—"} including
              feature lookup and a full SHAP explanation.
            </>
          }
        >
          <DecisionDemo shortlist={gallery as any} threshold={cost.empirical_optimal_threshold} />
          <div className="card" style={{ marginTop: 16 }}>
            <div className="mono" style={{ fontSize: ".82rem", color: "var(--text-secondary)", overflowX: "auto" }}>
              <div className="muted"># from anywhere, once deployed</div>
              curl -s &quot;https://&lt;your-deployment&gt;.vercel.app/api/decision?sk_id_curr={gallery[Math.floor(gallery.length / 2)]?.sk_id_curr}&quot;
            </div>
          </div>
        </Section>

        <footer className="section" style={{ paddingBottom: 80 }}>
          <div className="wrap">
            <div className="grid cols-2">
              <div>
                <h3>Run it locally</h3>
                <div className="mono card" style={{ fontSize: ".82rem", lineHeight: 1.9 }}>
                  git clone {GH}.git
                  <br />
                  uv venv .venv &amp;&amp; uv pip install -e &quot;.[dev]&quot;
                  <br />
                  python scripts/run_pipeline.py
                  <br />
                  uvicorn creditlens.api.main:app --reload
                </div>
              </div>
              <div>
                <h3>Notes</h3>
                <p style={{ fontSize: ".9rem" }}>
                  All numbers are from the default synthetic dataset (<code>creditlens.data.synth</code>), not the real
                  Kaggle competition. The <em>relative</em> findings — calibration ≫ AUC for the profit story, PSI
                  leading realized decay, parcelling for reject inference — are the reusable lessons and were designed
                  to reproduce genuine phenomena. Absolute metric values should not be quoted as &quot;what this
                  approach achieves on real data&quot;.
                </p>
                <p style={{ fontSize: ".9rem" }}>
                  <a href={GH}>GitHub</a> ·{" "}
                  <a href={`${GH}/blob/master/docs/MODEL_CARD.md`}>Model card</a> ·{" "}
                  <a href={`${GH}/blob/master/docs/LEAKAGE.md`}>Leakage audit</a>
                </p>
              </div>
            </div>
          </div>
        </footer>
      </main>
    </>
  );
}
