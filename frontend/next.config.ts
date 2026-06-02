import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Allow the Next.js dev server to accept requests proxied through a public
  // tunnel (ngrok / cloudflare) during demos. Dev-only; ignored in production.
  allowedDevOrigins: [
    "*.ngrok-free.app",
    "*.ngrok-free.dev",
    "*.ngrok.io",
    "*.ngrok.app",
    "*.ngrok.dev",
    "*.trycloudflare.com",
    "*.loca.lt",
  ],
  async rewrites() {
    return [
      {
        source: "/ai/:path*",
        destination: "http://localhost:8001/:path*",
      },
      {
        source: "/api/:path*",
        destination: "http://localhost:8000/:path*",
      },
      {
        // SeaweedFS blob fetch; prod uses nginx X-Accel-Redirect, dev proxies directly.
        source: "/blob/:path*",
        destination: "http://localhost:8333/:path*",
      },
    ];
  },
};

export default nextConfig;
