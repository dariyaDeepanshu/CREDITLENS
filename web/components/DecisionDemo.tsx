"use client";

import { useMemo, useState } from "react";

type Reason = { feature: string; shap_contribution: number; reason: string };
type GalleryItem = {
  sk_id_curr: number;
  calibrated_pd: number;
  decision: "approve" | "reject";
  actual_outcome: number;
  protected: Record<string, string | null>;
  reason_codes: Reason[];
};
type Result = {
  sk_id_curr: number;
  decision: "approve" | "reject";
  calibrated_probability_of_default: number;
  threshold: number;
  reason_codes: Reason[];
  protected_attributes_not_used_by_model?: Record<string, string | null>;
  actual_outcome_synthetic_ground_truth?: number;
  source: "cached" | "live";
};

function toResult(g: GalleryItem, threshold: number): Result {
  return {
    sk_id_curr: g.sk_id_curr,
    decision: g.decision,
    calibrated_probability_of_default: g.calibrated_pd,
    threshold,
    reason_codes: g.reason_codes,
    protected_attributes_not_used_by_model: g.protected,
    actual_outcome_synthetic_ground_truth: g.actual_outcome,
    source: "cached",
  };
}

function Gauge({ pd, threshold }: { pd: number; threshold: number }) {
  const max = 0.5;
  const pct = Math.min(pd / max, 1) * 100;
  const tPct = (threshold / max) * 100;
  return (
    <div>
      <div
        style={{
          position: "relative",
          height: 12,
          borderRadius: 6,
          background: "var(--surface-2)",
          border: "1px solid var(--border)",
          overflow: "hidden",
        }}
      >
        <div
          style={{
            position: "absolute",
            inset: 0,
            width: `${pct}%`,
            background: pd >= threshold ? "var(--bad)" : "var(--good)",
          }}
        />
        <div
          style={{
            position: "absolute",
            top: -3,
            bottom: -3,
            left: `${tPct}%`,
            width: 2,
            background: "var(--text-primary)",
          }}
        />
      </div>
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: ".72rem", color: "var(--text-muted)", marginTop: 4 }}>
        <span>0</span>
        <span>cost-optimal threshold {threshold}</span>
        <span>{max}</span>
      </div>
    </div>
  );
}

export function DecisionDemo({ shortlist, threshold }: { shortlist: GalleryItem[]; threshold: number }) {
  const byId = useMemo(() => new Map(shortlist.map((g) => [g.sk_id_curr, g])), [shortlist]);
  const [result, setResult] = useState<Result>(() => toResult(shortlist[Math.floor(shortlist.length * 0.7)], threshold));
  const [customId, setCustomId] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  function pick(id: number) {
    setErr(null);
    const g = byId.get(id);
    if (g) setResult(toResult(g, threshold));
    void queryLive(id);
  }

  async function queryLive(id: number) {
    setBusy(true);
    try {
      const r = await fetch(`/api/decision?sk_id_curr=${id}`, { cache: "no-store" });
      const j = await r.json();
      if (!r.ok || j.error) {
        if (!byId.has(id)) setErr(j.error || `No decision for ${id}`);
        return;
      }
      setResult({ ...j, source: "live" });
    } catch {
      if (!byId.has(id)) setErr("Live API unreachable — deploy to Vercel, or pick a sample applicant above (served from cached results).");
    } finally {
      setBusy(false);
    }
  }

  function submitCustom(e: React.FormEvent) {
    e.preventDefault();
    const id = parseInt(customId, 10);
    if (!Number.isFinite(id)) return;
    setErr(null);
    void queryLive(id);
  }

  const r = result;
  const wrong =
    r.actual_outcome_synthetic_ground_truth != null &&
    ((r.decision === "approve" && r.actual_outcome_synthetic_ground_truth === 1) ||
      (r.decision === "reject" && r.actual_outcome_synthetic_ground_truth === 0));

  return (
    <div className="grid cols-2" style={{ alignItems: "start" }}>
      <div className="card">
        <h3>Pick a sample applicant</h3>
        <p style={{ fontSize: ".88rem" }}>
          60 applicants from the held-out test split, sorted by calibrated default probability. Clicking shows the cached
          decision instantly and re-queries <code>/api/decision</code> live.
        </p>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 10 }}>
          {shortlist.map((g) => (
            <button
              key={g.sk_id_curr}
              onClick={() => pick(g.sk_id_curr)}
              className="pill"
              style={{
                cursor: "pointer",
                borderColor: g.sk_id_curr === r.sk_id_curr ? "var(--accent)" : undefined,
                color: g.sk_id_curr === r.sk_id_curr ? "var(--accent-ink)" : undefined,
              }}
              title={`calibrated PD ${g.calibrated_pd}`}
            >
              {g.sk_id_curr}
            </button>
          ))}
        </div>
        <form onSubmit={submitCustom} style={{ display: "flex", gap: 8, marginTop: 16 }}>
          <input
            value={customId}
            onChange={(e) => setCustomId(e.target.value)}
            placeholder="or any SK_ID_CURR (100000–139999)"
            inputMode="numeric"
            style={{
              flex: 1,
              padding: "9px 12px",
              borderRadius: 8,
              border: "1px solid var(--border-strong)",
              background: "var(--surface-1)",
              color: "var(--text-primary)",
              font: "inherit",
              fontSize: ".9rem",
            }}
          />
          <button className="btn primary" type="submit">
            Query
          </button>
        </form>
        {err ? <p style={{ color: "var(--bad)", fontSize: ".84rem", marginTop: 10 }}>{err}</p> : null}
      </div>

      <div className="card">
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
          <h3 style={{ margin: 0 }}>
            Applicant <span className="mono">{r.sk_id_curr}</span>
          </h3>
          <span className="pill" style={{ fontSize: ".72rem" }}>
            {busy ? "querying…" : r.source === "live" ? "live /api/decision" : "cached result"}
          </span>
        </div>

        <div style={{ display: "flex", alignItems: "baseline", gap: 12, margin: "14px 0 8px" }}>
          <span className={`pill ${r.decision}`} style={{ fontSize: ".9rem", padding: "5px 14px" }}>
            {r.decision.toUpperCase()}
          </span>
          <span className="mono" style={{ fontSize: "1.2rem", fontWeight: 640 }}>
            PD {(r.calibrated_probability_of_default * 100).toFixed(1)}%
          </span>
        </div>
        <Gauge pd={r.calibrated_probability_of_default} threshold={r.threshold} />

        <h4 style={{ fontSize: ".82rem", textTransform: "uppercase", letterSpacing: ".05em", color: "var(--text-muted)", margin: "18px 0 8px" }}>
          Adverse-action reason codes (top-3 SHAP contributors)
        </h4>
        {r.reason_codes.length ? (
          <ol style={{ margin: 0, paddingLeft: 18, fontSize: ".9rem" }}>
            {r.reason_codes.map((c) => (
              <li key={c.feature} style={{ marginBottom: 4 }}>
                {c.reason}{" "}
                <span className="mono muted" style={{ fontSize: ".8rem" }}>
                  ({c.feature} +{c.shap_contribution.toFixed(3)})
                </span>
              </li>
            ))}
          </ol>
        ) : (
          <p style={{ fontSize: ".88rem" }}>No feature pushed the risk score up — approved comfortably.</p>
        )}

        {r.protected_attributes_not_used_by_model ? (
          <p style={{ fontSize: ".82rem", marginTop: 14, color: "var(--text-muted)" }}>
            Not seen by the model (audit-only):{" "}
            {Object.entries(r.protected_attributes_not_used_by_model)
              .map(([k, v]) => `${k}=${v}`)
              .join("  ·  ")}
          </p>
        ) : null}
        {r.actual_outcome_synthetic_ground_truth != null ? (
          <p style={{ fontSize: ".82rem", marginTop: 4, color: wrong ? "var(--bad)" : "var(--text-muted)" }}>
            Synthetic ground truth: this applicant {r.actual_outcome_synthetic_ground_truth === 1 ? "did default" : "did not default"}
            {wrong ? " — the decision was wrong for this case" : ""}.
          </p>
        ) : null}
      </div>
    </div>
  );
}
