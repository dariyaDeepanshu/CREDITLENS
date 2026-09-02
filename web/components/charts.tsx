"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer as RC,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

// wrap ResponsiveContainer with sane defaults: debounce resize (avoids a
// ResizeObserver feedback loop inside flex/grid) and no mount animation
function ResponsiveContainer(props: any) {
  return <RC debounce={60} {...props} />;
}

const AXIS = { stroke: "var(--border-strong)", tick: { fill: "var(--text-muted)", fontSize: 11 } };
const GRID = "var(--grid)";
const S = ["var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--series-4)", "var(--series-5)", "var(--series-6)"];

function Box({ title, note, children }: { title: string; note?: React.ReactNode; children: React.ReactNode }) {
  return (
    <div className="chart-card">
      <p className="chart-title">{title}</p>
      {children}
      {note ? <p className="chart-note">{note}</p> : null}
    </div>
  );
}

export function Legend({ items }: { items: { label: string; color: string; dot?: boolean }[] }) {
  return (
    <div className="legend">
      {items.map((it) => (
        <span key={it.label}>
          <i className={it.dot ? "dot" : ""} style={{ background: it.color }} />
          {it.label}
        </span>
      ))}
    </div>
  );
}

function TT({ active, payload, label, fmt }: any) {
  if (!active || !payload?.length) return null;
  return (
    <div className="tooltip">
      <div className="t-row" style={{ marginBottom: 4 }}>
        <span className="t-key">{label}</span>
      </div>
      {payload.map((p: any) => (
        <div className="t-row" key={p.dataKey}>
          <span className="t-key" style={{ color: p.color || p.stroke }}>
            {p.name}
          </span>
          <span>{fmt ? fmt(p.value) : p.value}</span>
        </div>
      ))}
    </div>
  );
}

/* ---- models: AUC by model ------------------------------------------------ */
export function BaselineChart({ data }: { data: { model: string; auc: number; kind: string }[] }) {
  return (
    <Box
      title="Test AUC — three baselines and the champion"
      note="The champion beats the WoE scorecard (a technique banks actually use) by only +0.0039 AUC. The modelling was not the lever."
    >
      <ResponsiveContainer width="100%" height={230}>
        <BarChart data={data} layout="vertical" margin={{ left: 8, right: 44, top: 4, bottom: 4 }}>
          <CartesianGrid stroke={GRID} horizontal={false} />
          <XAxis type="number" domain={[0.5, 0.78]} {...AXIS} tickFormatter={(v) => v.toFixed(2)} />
          <YAxis type="category" dataKey="model" width={150} {...AXIS} />
          <Tooltip content={<TT fmt={(v: number) => v.toFixed(4)} />} cursor={{ fill: "var(--surface-2)" }} />
          <Bar isAnimationActive={false} dataKey="auc" radius={[0, 4, 4, 0]} barSize={22} label={{ position: "right", fill: "var(--text-secondary)", fontSize: 11, formatter: (v: number) => v.toFixed(4) }}>
            {data.map((d, i) => (
              <Cell key={i} fill={d.kind === "champion" ? S[0] : "var(--border-strong)"} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </Box>
  );
}

/* ---- calibration: reliability curve ------------------------------------- */
export function ReliabilityChart({ data }: { data: { series: string; predicted: number; observed: number }[] }) {
  const raw = data.filter((d) => d.series === "raw");
  const cal = data.filter((d) => d.series === "calibrated");
  const merged = raw.map((r) => ({ predicted: r.predicted, raw: r.observed }));
  const calMerged = cal.map((r) => ({ predicted: r.predicted, calibrated: r.observed }));
  const all = [...merged, ...calMerged].sort((a, b) => a.predicted - b.predicted);
  return (
    <Box
      title="Reliability — observed default rate vs. predicted probability"
      note="Same ranking (AUC unchanged), but the raw class-weighted model is not a probability until calibrated: ECE 0.239 → 0.011."
    >
      <Legend
        items={[
          { label: "raw LightGBM", color: S[1], dot: true },
          { label: "Platt-calibrated", color: S[0], dot: true },
          { label: "perfect calibration", color: "var(--text-muted)" },
        ]}
      />
      <ResponsiveContainer width="100%" height={260}>
        <LineChart data={all} margin={{ left: 4, right: 12, top: 4, bottom: 4 }}>
          <CartesianGrid stroke={GRID} />
          <XAxis type="number" dataKey="predicted" domain={[0, 0.6]} {...AXIS} tickFormatter={(v) => v.toFixed(1)} />
          <YAxis domain={[0, 0.6]} {...AXIS} tickFormatter={(v) => v.toFixed(1)} />
          <Tooltip content={<TT fmt={(v: number) => (v == null ? "—" : v.toFixed(3))} />} />
          <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 0.6, y: 0.6 }]} stroke="var(--text-muted)" strokeDasharray="4 4" />
          <Line isAnimationActive={false} dataKey="raw" name="raw" stroke={S[1]} strokeWidth={2} dot={{ r: 3 }} connectNulls />
          <Line isAnimationActive={false} dataKey="calibrated" name="calibrated" stroke={S[0]} strokeWidth={2} dot={{ r: 3 }} connectNulls />
        </LineChart>
      </ResponsiveContainer>
    </Box>
  );
}

/* ---- cost threshold: profit curve ------------------------------------- */
export function ProfitChart({
  data,
  optimal,
}: {
  data: { threshold: number; expected_profit_per_applicant: number }[];
  optimal: number;
}) {
  return (
    <Box
      title="Expected profit per applicant vs. decision threshold"
      note={`Closed form t* = margin/(margin+LGD) = 0.118; the empirical optimum lands at ${optimal}. At the naive t=0.5 the policy approves everyone and loses money.`}
    >
      <ResponsiveContainer width="100%" height={280}>
        <LineChart data={data} margin={{ left: 12, right: 12, top: 4, bottom: 4 }}>
          <CartesianGrid stroke={GRID} />
          <XAxis dataKey="threshold" type="number" domain={[0, 0.55]} {...AXIS} tickFormatter={(v) => v.toFixed(2)} />
          <YAxis {...AXIS} tickFormatter={(v) => `${(v / 1000).toFixed(0)}k`} />
          <Tooltip content={<TT fmt={(v: number) => `cu ${Math.round(v).toLocaleString()}`} />} />
          <ReferenceLine y={0} stroke="var(--border-strong)" />
          <ReferenceLine x={optimal} stroke={S[2]} strokeWidth={2} label={{ value: `optimal ${optimal}`, fill: S[2], fontSize: 11, position: "top" }} />
          <ReferenceLine x={0.5} stroke={S[1]} strokeDasharray="4 4" label={{ value: "naive 0.5", fill: S[1], fontSize: 11, position: "top" }} />
          <Line isAnimationActive={false} dataKey="expected_profit_per_applicant" name="profit/applicant" stroke={S[0]} strokeWidth={2} dot={false} />
        </LineChart>
      </ResponsiveContainer>
    </Box>
  );
}

/* ---- fairness: FPR by region --------------------------------------- */
export function FairnessChart({ data }: { data: { region: string; fpr: number; calib_gap: number }[] }) {
  return (
    <Box
      title="False-positive rate by region — creditworthy applicants wrongly rejected"
      note="REGION_C is doubly disadvantaged: the highest FPR and the worst calibration gap (model under-reads its true risk). Mitigation via per-group thresholds costs cu 1,853/applicant and is legally fraught — see the model card."
    >
      <ResponsiveContainer width="100%" height={230}>
        <BarChart data={data} margin={{ left: 8, right: 12, top: 8, bottom: 4 }}>
          <CartesianGrid stroke={GRID} vertical={false} />
          <XAxis dataKey="region" {...AXIS} />
          <YAxis domain={[0, 0.5]} {...AXIS} tickFormatter={(v) => v.toFixed(2)} />
          <Tooltip content={<TT fmt={(v: number) => v.toFixed(3)} />} cursor={{ fill: "var(--surface-2)" }} />
          <Bar isAnimationActive={false} dataKey="fpr" name="FPR" radius={[4, 4, 0, 0]} barSize={46} label={{ position: "top", fill: "var(--text-secondary)", fontSize: 11, formatter: (v: number) => v.toFixed(3) }}>
            {data.map((d, i) => (
              <Cell key={i} fill={d.region === "REGION_C" ? S[1] : S[0]} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </Box>
  );
}

/* ---- monitoring: PSI by month ------------------------------------- */
export function DriftChart({ data }: { data: any[] }) {
  return (
    <Box
      title="Population Stability Index by month, 2019 production stream"
      note="Two regimes induced from 2019-07 (an income-reporting shift + a bureau-score recalibration). PSI ≥ 0.25 is the industry 'significant' cutoff. Region PSI (a brand-new category appears) hits 3.4 the same month — off this scale. The alert leads: realized AUC never visibly degrades — the drift landed in calibration, not ranking."
    >
      <Legend
        items={[
          { label: "score PSI", color: S[0] },
          { label: "income PSI", color: S[2] },
          { label: "significant (0.25)", color: "var(--bad)" },
        ]}
      />
      <ResponsiveContainer width="100%" height={260}>
        <LineChart data={data} margin={{ left: 4, right: 12, top: 4, bottom: 4 }}>
          <CartesianGrid stroke={GRID} />
          <XAxis dataKey="month" {...AXIS} tickFormatter={(m: string) => m.slice(5)} />
          <YAxis domain={[0, 0.5]} {...AXIS} tickFormatter={(v) => v.toFixed(2)} />
          <Tooltip content={<TT fmt={(v: number) => v.toFixed(3)} />} />
          <ReferenceLine y={0.25} stroke="var(--bad)" strokeDasharray="4 4" />
          <ReferenceLine x="2019-07" stroke="var(--text-muted)" label={{ value: "drift starts", fontSize: 10, fill: "var(--text-muted)", position: "insideTopRight" }} />
          <Line isAnimationActive={false} dataKey="score_psi" name="score PSI" stroke={S[0]} strokeWidth={2} dot={false} />
          <Line isAnimationActive={false} dataKey="income_psi" name="income PSI" stroke={S[2]} strokeWidth={2} dot={false} />
        </LineChart>
      </ResponsiveContainer>
    </Box>
  );
}

/* ---- reject inference: reject-region AUC by method --------------- */
export function RejectChart({
  data,
  acceptOnly,
  oracle,
}: {
  data: { method: string; auc: number }[];
  acceptOnly: number;
  oracle: number;
}) {
  return (
    <Box
      title="Reject inference — test AUC on the region the accept-only model never saw"
      note="An incumbent scorecard approves ~68%; the rejected slice defaults 1.9× as often. Parcelling (fuzzy augmentation) recovers ~96% of the accept-only → oracle gap; inverse-propensity reweighting does not help."
    >
      <ResponsiveContainer width="100%" height={230}>
        <BarChart data={data} margin={{ left: 8, right: 12, top: 8, bottom: 4 }}>
          <CartesianGrid stroke={GRID} vertical={false} />
          <XAxis dataKey="method" {...AXIS} />
          <YAxis domain={[Math.min(acceptOnly, ...data.map((d) => d.auc)) - 0.006, oracle + 0.004]} {...AXIS} tickFormatter={(v) => v.toFixed(3)} />
          <Tooltip content={<TT fmt={(v: number) => v.toFixed(4)} />} cursor={{ fill: "var(--surface-2)" }} />
          <ReferenceLine y={oracle} stroke={S[2]} strokeDasharray="4 4" label={{ value: "oracle", fill: S[2], fontSize: 10, position: "right" }} />
          <ReferenceLine y={acceptOnly} stroke={S[1]} strokeDasharray="4 4" label={{ value: "accept-only", fill: S[1], fontSize: 10, position: "right" }} />
          <Bar isAnimationActive={false} dataKey="auc" barSize={44} radius={[4, 4, 0, 0]} label={{ position: "top", fill: "var(--text-secondary)", fontSize: 10, formatter: (v: number) => v.toFixed(3) }}>
            {data.map((d, i) => (
              <Cell key={i} fill={d.method === "parcelling" ? S[0] : "var(--border-strong)"} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </Box>
  );
}

/* ---- survival: default term structure by PD band --------------- */
export function SurvivalChart({ data }: { data: any[] }) {
  return (
    <Box
      title="Cumulative default incidence by month, by champion-PD decile"
      note="Log-rank χ² ≈ 769, p ≈ 0 — the PD score stratifies timing, not just lifetime odds. Cox C-index 0.742 ≈ the champion's binary AUC, but adds the per-applicant term structure a binary PD can't produce (the input to a staged IFRS 9 / CECL calculation)."
    >
      <Legend
        items={[
          { label: "lowest-risk decile", color: S[2] },
          { label: "median decile", color: S[3] },
          { label: "highest-risk decile", color: S[1] },
        ]}
      />
      <ResponsiveContainer width="100%" height={250}>
        <LineChart data={data} margin={{ left: 4, right: 12, top: 4, bottom: 4 }}>
          <CartesianGrid stroke={GRID} />
          <XAxis dataKey="month" {...AXIS} tickFormatter={(v) => `${v}mo`} />
          <YAxis {...AXIS} tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
          <Tooltip content={<TT fmt={(v: number) => `${(v * 100).toFixed(1)}%`} />} />
          <Line isAnimationActive={false} dataKey="low" name="lowest decile" stroke={S[2]} strokeWidth={2} dot={{ r: 3 }} />
          <Line isAnimationActive={false} dataKey="mid" name="median decile" stroke={S[3]} strokeWidth={2} dot={{ r: 3 }} />
          <Line isAnimationActive={false} dataKey="high" name="highest decile" stroke={S[1]} strokeWidth={2} dot={{ r: 3 }} />
        </LineChart>
      </ResponsiveContainer>
    </Box>
  );
}

/* ---- uplift: incremental profit by targeting policy ------------ */
export function UpliftChart({ data }: { data: { policy: string; value: number; kind: string }[] }) {
  return (
    <Box
      title="Uplift — incremental profit per 1,000 customers, by limit-increase targeting policy"
      note="Blanket treatment barely breaks even (ATE +1.7/customer). Targeting predicted-positive uplift roughly doubles a response model and beats treat-all ~9×. A response model keeps promoting customers who'd have been fine anyway."
    >
      <ResponsiveContainer width="100%" height={240}>
        <BarChart data={data} layout="vertical" margin={{ left: 8, right: 60, top: 4, bottom: 4 }}>
          <CartesianGrid stroke={GRID} horizontal={false} />
          <XAxis type="number" {...AXIS} tickFormatter={(v) => `${(v / 1000).toFixed(0)}k`} />
          <YAxis type="category" dataKey="policy" width={180} {...AXIS} />
          <Tooltip content={<TT fmt={(v: number) => `+${Math.round(v).toLocaleString()}`} />} cursor={{ fill: "var(--surface-2)" }} />
          <Bar isAnimationActive={false} dataKey="value" barSize={20} radius={[0, 4, 4, 0]} label={{ position: "right", fill: "var(--text-secondary)", fontSize: 11, formatter: (v: number) => `+${Math.round(v).toLocaleString()}` }}>
            {data.map((d, i) => (
              <Cell key={i} fill={d.kind === "uplift" ? S[0] : d.kind === "oracle" ? S[2] : "var(--border-strong)"} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </Box>
  );
}
