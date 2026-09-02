import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "CreditLens — cost-sensitive credit-risk decisioning",
  description:
    "A loan-default decisioning platform that optimises expected profit, calibrates its probabilities, audits itself for disparate impact, and detects drift. Interactive walkthrough of the full pipeline with a live decision API.",
};

const themeScript = `
try {
  var t = localStorage.getItem('cl-theme');
  if (t) document.documentElement.setAttribute('data-theme', t);
} catch (e) {}
`;

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeScript }} />
      </head>
      <body>{children}</body>
    </html>
  );
}
