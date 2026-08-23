/** @type {import('next').NextConfig} */
// BACKEND_INTERNAL_URL lets cloud platforms (or local dev) point the
// server-side proxy at the backend's real address (e.g. https://your-api.onrender.com
// in production) without touching any component code, which always just calls "/api/...".
let BACKEND_URL = process.env.BACKEND_INTERNAL_URL || "http://localhost:8000";

// Strip any trailing slash(es) — "https://x.onrender.com/" would otherwise produce
// a "//:path*" destination and Next.js rejects that at build time with
// "Error: Invalid rewrite found".
BACKEND_URL = BACKEND_URL.replace(/\/+$/, "");

// Missing protocol is the other common cause of the same build error — fail loudly
// here instead of letting Next.js's validator throw an unhelpful message.
if (!/^https?:\/\//i.test(BACKEND_URL)) {
  throw new Error(
    `BACKEND_INTERNAL_URL must start with http:// or https:// — got "${BACKEND_URL}". ` +
      `Set it in Vercel under Settings → Environment Variables, e.g. https://your-api.onrender.com`
  );
}

const nextConfig = {
  reactStrictMode: true,
  async rewrites() {
    return [
      { source: "/api/:path*", destination: `${BACKEND_URL}/:path*` },
    ];
  },
};
module.exports = nextConfig;
