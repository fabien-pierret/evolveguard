/**
 * Cloudflare Worker Entrypoint — EvolveGuard Anti-Overfitting Auditor
 * Custom Domain: https://evolve.wallstreetdebug.com
 *
 * Endpoints:
 *   GET  /                    -> Institutional Quant Web-App SPA
 *   GET  /favicon.svg         -> Crisp SVG Icon
 *   GET  /api/health          -> Scientific Metadata & CERN DOI Manifest
 *   GET  /api/skill/preview   -> Hermes Skill `evolveguard-auditor` SKILL.md preview
 *   POST /api/audit/run       -> Theorems 1 & 2 Genealogical Ratchet + Slepian Reversal + Q-DSR_nu^evo
 *   POST /api/audit/csv       -> Theorem 3 Full 4-Pillar Minimax SIPS_infinity^evo CSV Backtest Audit
 */

import { CLIENT_BUNDLE_JS, OG_IMAGE_B64, SKILL_PREVIEW_MD } from "./generated/assets.ts";
import { auditReturnsCsvEdge, computeGenealogicalAudit } from "./math/evolveguard.ts";
import type { GenealogicalInput } from "./math/evolveguard.ts";
import { renderEvolveGuardHtml } from "./ui/template.ts";

export interface WorkerEnv {
  APP_VERSION?: string;
  HUB_URL?: string;
  AUDIT_HUB_URL?: string;
  STRIPE_PRO_MONTHLY_URL?: string;
  STRIPE_DESK_MONTHLY_URL?: string;
  GUMROAD_CLUB_URL?: string;
  GUMROAD_SUBSCRIBE_URL?: string;
  GITHUB_REPO_URL?: string;
  ORCID_URL?: string;
}

const MAX_BODY_BYTES = 2 * 1024 * 1024;

const OG_IMAGE_BYTES = Uint8Array.from(atob(OG_IMAGE_B64), (c) => c.charCodeAt(0));

const SITEMAP_XML = `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url>
    <loc>https://evolve.wallstreetdebug.com/</loc>
    <lastmod>2026-11-29</lastmod>
    <changefreq>weekly</changefreq>
    <priority>1.0</priority>
  </url>
</urlset>
`;

const STRICT_CSP =
  "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'";

const DOIS = {
  software_v1: "10.5281/zenodo.24591062",
  paper1_qdsr: "10.5281/zenodo.24591340",
  paper2_llm_cbd: "10.5281/zenodo.24591378",
  paper3_sips_mia: "10.5281/zenodo.24591422",
  paper4_evolveguard: "10.5281/zenodo.24608677",
};

const SECURITY_HEADERS: Record<string, string> = {
  "X-Content-Type-Options": "nosniff",
  "X-Frame-Options": "DENY",
  "Referrer-Policy": "strict-origin-when-cross-origin",
  "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
};

function finalizeResponse(request: Request, response: Response): Response {
  const url = new URL(request.url);
  const isWorkersDev = url.hostname.endsWith(".workers.dev");
  const isHead = request.method === "HEAD";
  if (!isWorkersDev && !isHead) return response;
  const headers = new Headers(response.headers);
  if (isWorkersDev) {
    headers.set("X-Robots-Tag", "noindex, nofollow");
  }
  return new Response(isHead ? null : response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Methods": "GET, HEAD, POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type",
      ...SECURITY_HEADERS,
    },
  });
}

async function readBoundedText(request: Request): Promise<string> {
  const lenHeader = request.headers.get("content-length");
  if (lenHeader && Number(lenHeader) > MAX_BODY_BYTES) throw new Error("PAYLOAD_TOO_LARGE");
  const reader = request.body?.getReader();
  if (!reader) return "";
  const chunks: Uint8Array[] = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      total += value.byteLength;
      if (total > MAX_BODY_BYTES) {
        await reader.cancel();
        throw new Error("PAYLOAD_TOO_LARGE");
      }
      chunks.push(value);
    }
  }
  const merged = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }
  return new TextDecoder().decode(merged);
}

async function sha256Hex(text: string): Promise<string> {
  const bytes = new TextEncoder().encode(text);
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(digest)
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

export default {
  async fetch(request: Request, env: WorkerEnv): Promise<Response> {
    const resp = await handleRequest(request, env);
    return finalizeResponse(request, resp);
  },
};

async function handleRequest(request: Request, env: WorkerEnv): Promise<Response> {
  const url = new URL(request.url);
  const path = url.pathname;

  if (request.method === "OPTIONS") {
    return new Response(null, {
      status: 204,
      headers: {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, HEAD, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type",
      },
    });
  }

  const isGetOrHead = request.method === "GET" || request.method === "HEAD";

  try {
    if (isGetOrHead && path === "/robots.txt") {
      return new Response(
        "User-agent: *\nAllow: /\n# AI context: https://evolve.wallstreetdebug.com/llms.txt\nSitemap: https://evolve.wallstreetdebug.com/sitemap.xml\n",
        {
          status: 200,
          headers: { "Content-Type": "text/plain; charset=utf-8", "Cache-Control": "public, max-age=86400", ...SECURITY_HEADERS },
        }
      );
    }

    if (isGetOrHead && path === "/sitemap.xml") {
      return new Response(SITEMAP_XML, {
        status: 200,
        headers: { "Content-Type": "application/xml; charset=utf-8", "Cache-Control": "public, max-age=3600", ...SECURITY_HEADERS },
      });
    }

    if (isGetOrHead && path === "/og-image.png") {
      return new Response(OG_IMAGE_BYTES, {
        status: 200,
        headers: { "Content-Type": "image/png", "Cache-Control": "public, max-age=86400", ...SECURITY_HEADERS },
      });
    }

    if (isGetOrHead && path === "/app.js") {
      return new Response(CLIENT_BUNDLE_JS, {
        status: 200,
        headers: {
          "Content-Type": "application/javascript; charset=utf-8",
          "Cache-Control": "public, max-age=300",
          ...SECURITY_HEADERS,
        },
      });
    }

    if (isGetOrHead && path === "/llms.txt") {
      const llmsTxt = [
        "# EvolveGuard — Certified Anti-Overfitting Evaluator for Evolutionary LLM Search & Numerai",
        "",
        "> Author: Fabien Pierret (Independent Researcher, ORCID: 0009-0001-1223-2170, X: @SiliconDeskHQ https://x.com/SiliconDeskHQ)",
        "> Website: https://evolve.wallstreetdebug.com",
        "> WallStreetDebug Hub: https://wallstreetdebug.com",
        "> Companion Auditor: https://audit.wallstreetdebug.com",
        "> GitHub (MIT): https://github.com/fabien-pierret/evolveguard",
        "> CERN Zenodo DOIs: 10.5281/zenodo.24608677 (EvolveGuard Preprint & Lean 4) | 10.5281/zenodo.24591062 | 10.5281/zenodo.24591340 | 10.5281/zenodo.24591378 | 10.5281/zenodo.24591422",
        "",
        "## Core Scientific Discovery (Theorems 1–4; Lean 4 Machine-Checked Algebraic Cores of Theorems 1 & 3)",
        "1. Theorem 1 (Genealogical Ratchet Law & Slepian Reversal): Under elitist MAP-Elites / LLM code-diff evolution (OpenEvolve, MadEvolve, QuantEvolve, SwarmEvolve), positive parent-child inheritance correlation rho reverses Slepian's inequality, inflating null maxima from O(sqrt(2 ln N)) to Theta(sqrt(G * c_2(lambda))) — verified to 0.08% error (12.92 vs 12.93 theory at G=100, lambda=10, d=252 vs 3.24 static; 18.92x Slepian reversal gap at rho=0.98).",
        "2. Theorem 2 (Heavy-Tail Student-t_nu Single-Big-Jump & MAP-Elites Tree Cardinality M_gen(N, U)): Static DSR(N) (e.g., MadEvolve Sec. 7, arXiv:2605.23007) collapses to 100.0% false positives; EvolveGuard Heavy-Tail Q-DSR_nu^evo restores nominal alpha=5% control (3.0%-5.4% FPR across t_2.5..Gaussian). Corollary 2.1 quantifies SwarmEvolve (arXiv:2611.08483) latent KV-cache overfitting velocity.",
        "3. Theorem 3 (Minimax SIPS_infinity^evo Hard Veto): Non-compensatory max-veto across Q-DSR_nu^evo, Purged Walk-Forward/CPCV + Thresholdout Vault, execution/outlier invariance, and closed-form Manski-Rosenbaum Berkson selection bounds blocks 100.0% of single-mode evolutionary cheats (where linear averages miss 70%-100%) with 0.0% false rejections on true alpha.",
        "4. Theorem 4 (Evolutionary Overfitting Cliff & Optimal Stopping G*): Halts evolution automatically at G*, saving 72.6% of LLM inference spend and achieving 5.11x higher live OOS Sharpe per USD.",
        "5. Numerai v5.2 Competition-to-Live: 4-era purging/embargo + feature neutralization + EvolveGuard gate achieves +1.660 vs +1.311 live CORR Sharpe (80% win rate across 15 independent markets) while cutting max feature exposure by -74.0%.",
        "",
        "## Live Edge JSON API Endpoints",
        "- GET  https://evolve.wallstreetdebug.com/api/health",
        "- GET  https://evolve.wallstreetdebug.com/api/skill/preview",
        "- POST https://evolve.wallstreetdebug.com/api/audit/run",
        "- POST https://evolve.wallstreetdebug.com/api/audit/csv",
      ].join("\n");
      return new Response(llmsTxt, {
        status: 200,
        headers: { "Content-Type": "text/plain; charset=utf-8", "Cache-Control": "public, max-age=3600", ...SECURITY_HEADERS },
      });
    }

    if (isGetOrHead && path === "/favicon.svg") {
      const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" rx="14" fill="#121110"/><rect x="3" y="3" width="58" height="58" rx="11" fill="none" stroke="#E84A27" stroke-width="3"/><text x="32" y="42" text-anchor="middle" font-family="ui-monospace,monospace" font-weight="800" font-size="24" fill="#F5F2EB">EG</text></svg>`;
      return new Response(svg, {
        status: 200,
        headers: { "Content-Type": "image/svg+xml; charset=utf-8", "Cache-Control": "public, max-age=86400", ...SECURITY_HEADERS },
      });
    }

    if (isGetOrHead && (path === "/" || path === "/index.html")) {
      const html = renderEvolveGuardHtml({
        appVersion: env.APP_VERSION || "1.0.0",
        hubUrl: env.HUB_URL || "https://wallstreetdebug.com",
        auditHubUrl: env.AUDIT_HUB_URL || "https://audit.wallstreetdebug.com",
        stripeProUrl: env.STRIPE_PRO_MONTHLY_URL || env.GUMROAD_CLUB_URL || "",
        stripeDeskUrl: env.STRIPE_DESK_MONTHLY_URL || env.GUMROAD_CLUB_URL || "",
        gumroadSubscribeUrl: env.GUMROAD_SUBSCRIBE_URL || "https://fabienpierret.gumroad.com/subscribe",
        githubRepoUrl: env.GITHUB_REPO_URL || "https://github.com/fabien-pierret/evolveguard",
        orcidUrl: env.ORCID_URL || "https://orcid.org/0009-0001-1223-2170",
      });
      return new Response(html, {
        status: 200,
        headers: {
          "Content-Type": "text/html; charset=utf-8",
          "Content-Security-Policy": STRICT_CSP,
          "Cache-Control": "public, max-age=180",
          ...SECURITY_HEADERS,
        },
      });
    }

    if (isGetOrHead && path === "/api/health") {
      return jsonResponse({
        status: "ok",
        service: "evolveguard-auditor",
        version: env.APP_VERSION || "1.0.0",
        author: "Fabien Pierret",
        orcid: "0009-0001-1223-2170",
        foundation_dois: DOIS,
      });
    }

    if (isGetOrHead && path === "/api/skill/preview") {
      return new Response(SKILL_PREVIEW_MD, {
        status: 200,
        headers: { "Content-Type": "text/markdown; charset=utf-8", ...SECURITY_HEADERS },
      });
    }

    if (request.method === "POST" && path === "/api/audit/run") {
      const raw = await readBoundedText(request);
      const body = JSON.parse(raw) as GenealogicalInput;
      const result = computeGenealogicalAudit(body);
      const certificateSha256 = await sha256Hex(JSON.stringify(result));
      return jsonResponse({ ok: true, certificateSha256, result });
    }

    if (request.method === "POST" && path === "/api/audit/csv") {
      const raw = await readBoundedText(request);
      const body = JSON.parse(raw) as { csvText: string; params?: Partial<GenealogicalInput> };
      if (!body || typeof body.csvText !== "string") {
        return jsonResponse({ ok: false, error: "Missing `csvText` string payload." }, 400);
      }
      const result = auditReturnsCsvEdge(body.csvText, body.params || {});
      const certificateSha256 = await sha256Hex(JSON.stringify(result));
      return jsonResponse({ ok: true, certificateSha256, result });
    }

    return jsonResponse({ ok: false, error: "Not found" }, 404);
  } catch (err) {
    const msg = err instanceof Error ? err.message : "Unknown error";
    const status = msg === "PAYLOAD_TOO_LARGE" ? 413 : 400;
    return jsonResponse({ ok: false, error: msg }, status);
  }
}
