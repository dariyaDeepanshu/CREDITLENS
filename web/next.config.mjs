/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  // Pages here are statically generated (no server rendering). The live
  // decision endpoint is a standalone Python serverless function at
  // api/decision.py -- Vercel serves it independently of Next.js routing.
};

export default nextConfig;
