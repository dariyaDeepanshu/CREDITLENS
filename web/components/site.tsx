"use client";

import { useEffect, useState } from "react";

const NAV = [
  ["Result", "result"],
  ["Pipeline", "pipeline"],
  ["Leakage", "leakage"],
  ["Models", "models"],
  ["Calibration", "calibration"],
  ["Threshold", "threshold"],
  ["Fairness", "fairness"],
  ["Monitoring", "monitoring"],
  ["Stretch", "stretch"],
  ["Live API", "demo"],
];

export function Nav() {
  const [theme, setTheme] = useState<"light" | "dark" | null>(null);

  useEffect(() => {
    const stored = (typeof localStorage !== "undefined" && localStorage.getItem("cl-theme")) as
      | "light"
      | "dark"
      | null;
    const initial =
      stored ??
      (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    setTheme(initial);
  }, []);

  function toggle() {
    const next = theme === "dark" ? "light" : "dark";
    setTheme(next);
    document.documentElement.setAttribute("data-theme", next);
    try {
      localStorage.setItem("cl-theme", next);
    } catch {}
  }

  return (
    <nav className="nav">
      <div className="wrap nav-inner">
        <a className="brand" href="#top">
          CreditLens
        </a>
        <div className="links">
          {NAV.map(([label, id]) => (
            <a key={id} href={`#${id}`}>
              {label}
            </a>
          ))}
        </div>
        <button
          className="btn"
          style={{ padding: "6px 10px", marginLeft: 4 }}
          onClick={toggle}
          aria-label="Toggle colour theme"
        >
          {theme === "dark" ? "☀" : "☾"}
        </button>
      </div>
    </nav>
  );
}

export function Section({
  id,
  kicker,
  title,
  lede,
  children,
}: {
  id: string;
  kicker: string;
  title: string;
  lede?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <section className="section" id={id}>
      <div className="wrap">
        <div className="kicker">{kicker}</div>
        <h2>{title}</h2>
        {lede ? <p className="lede">{lede}</p> : null}
        <div style={{ marginTop: 28 }}>{children}</div>
      </div>
    </section>
  );
}

export function Stat({
  label,
  value,
  sub,
  tone,
}: {
  label: string;
  value: React.ReactNode;
  sub?: React.ReactNode;
  tone?: "pos" | "neg";
}) {
  return (
    <div className="card stat">
      <span className="label">{label}</span>
      <span className={`value${tone ? " " + tone : ""}`}>{value}</span>
      {sub ? <span className="sub">{sub}</span> : null}
    </div>
  );
}
