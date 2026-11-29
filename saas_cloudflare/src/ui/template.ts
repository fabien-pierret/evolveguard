/**
 * High-craft Institutional Quant Web-App Template for EvolveGuard (`evolve.wallstreetdebug.com`).
 * Matches the Wall Street Debug Club obsidian + vermilion + emerald editorial identity.
 */

export interface TemplateProps {
  appVersion: string;
  hubUrl: string;
  auditHubUrl: string;
  stripeProUrl: string;
  stripeDeskUrl: string;
  gumroadSubscribeUrl: string;
  githubRepoUrl: string;
  orcidUrl: string;
}

export function renderEvolveGuardHtml(props: TemplateProps): string {
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>EvolveGuard — Certified Anti-Overfitting Evaluator for OpenEvolve, MadEvolve, SwarmEvolve &amp; Numerai</title>
<meta name="description" content="Audit evolutionary LLM trading loops for Slepian Reversal, Heavy-Tail Q-DSR_nu, Minimax SIPS_infinity, and Optimal Stopping G*." />
<link rel="canonical" href="https://evolve.wallstreetdebug.com/" />
<link rel="icon" type="image/svg+xml" href="/favicon.svg" />
<link rel="alternate" type="text/plain" title="LLMs Context" href="/llms.txt" />
<meta property="og:type" content="website" />
<meta property="og:url" content="https://evolve.wallstreetdebug.com/" />
<meta property="og:title" content="EvolveGuard — Certified Anti-Overfitting Evaluator for OpenEvolve &amp; Numerai" />
<meta property="og:description" content="Audit evolutionary LLM trading loops for Slepian Reversal, Heavy-Tail Q-DSR_nu, Minimax SIPS_infinity, and Optimal Stopping G*." />
<meta property="og:image" content="https://evolve.wallstreetdebug.com/og-image.png" />
<meta property="og:image:width" content="1200" />
<meta property="og:image:height" content="630" />
<meta name="twitter:card" content="summary_large_image" />
<meta name="twitter:site" content="@SiliconDeskHQ" />
<meta name="twitter:title" content="EvolveGuard — Certified Anti-Overfitting Evaluator for OpenEvolve &amp; Numerai" />
<meta name="twitter:description" content="Stop evolutionary LLM search from manufacturing fake alpha. Live Slepian Reversal, Heavy-Tail Q-DSR_nu &amp; Minimax SIPS_infinity edge auditor." />
<meta name="twitter:image" content="https://evolve.wallstreetdebug.com/og-image.png" />
<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "SoftwareApplication",
  "name": "EvolveGuard Anti-Overfitting Evaluator",
  "applicationCategory": "FinanceApplication",
  "operatingSystem": "Web, Python, macOS, Linux",
  "url": "https://evolve.wallstreetdebug.com",
  "codeRepository": "https://github.com/fabien-pierret/evolveguard",
  "author": {
    "@type": "Person",
    "name": "Fabien Pierret",
    "sameAs": [
      "https://orcid.org/0009-0001-1223-2170",
      "https://github.com/fabien-pierret",
      "https://x.com/SiliconDeskHQ",
      "https://wallstreetdebug.com"
    ]
  },
  "description": "Certified anti-overfitting evaluator for evolutionary LLM search (OpenEvolve, MadEvolve, SwarmEvolve, QuantEvolve) and Numerai v5.2 pipelines, with Lean 4 machine-checked rational algebraic cores for Theorems 1 and 3."
}
</script>
<style>
  :root {
    --bg: #0f0e0d;
    --surface: #171614;
    --surface-2: #1f1d1a;
    --border: #2e2b26;
    --text: #f5f2eb;
    --muted: #a69f93;
    --accent: #e84a27;
    --teal: #10b981;
    --amber: #f59e0b;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Inter", "Helvetica Neue", Arial, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: radial-gradient(900px 460px at 85% 0%, rgba(232,74,39,0.12), transparent 70%), var(--bg);
    color: var(--text);
    font-family: var(--sans);
    line-height: 1.55;
  }
  a { color: #f5f2eb; text-decoration: none; }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 28px 22px 72px; }
  header {
    display: flex; justify-content: space-between; align-items: center; gap: 16px;
    border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 32px;
    flex-wrap: wrap;
  }
  .brand { display: flex; align-items: center; gap: 12px; font-weight: 800; letter-spacing: 0.02em; }
  .badge { font-family: var(--mono); font-size: 11px; padding: 3px 8px; border-radius: 4px; background: rgba(232,74,39,0.16); color: #ff7a59; border: 1px solid rgba(232,74,39,0.35); }
  .nav { display: flex; gap: 18px; font-size: 13px; color: var(--muted); flex-wrap: wrap; }
  .nav a:hover { color: var(--text); }
  .hero { margin-bottom: 28px; }
  .hero h1 { font-size: clamp(28px, 4vw, 44px); line-height: 1.1; font-weight: 850; letter-spacing: -0.02em; margin: 10px 0 12px; }
  .hero h1 span { color: var(--accent); }
  .hero p { max-width: 780px; color: var(--muted); font-size: 16px; }
  .grid { display: grid; grid-template-columns: 1.05fr 1fr; gap: 22px; align-items: start; }
  @media (max-width: 920px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 22px;
  }
  .card h2 { font-size: 16px; font-weight: 750; margin-bottom: 14px; display: flex; align-items: center; justify-content: space-between; }
  .tabs { display: flex; gap: 8px; margin-bottom: 16px; }
  .tab {
    background: var(--surface-2); border: 1px solid var(--border); color: var(--muted);
    padding: 8px 14px; border-radius: 8px; font-size: 13px; font-weight: 600; cursor: pointer;
  }
  .tab.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  .form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  label { display: flex; flex-direction: column; gap: 5px; font-size: 12px; color: var(--muted); font-family: var(--mono); }
  input, select, textarea {
    background: #0d0c0b; border: 1px solid var(--border); color: var(--text);
    border-radius: 7px; padding: 9px 10px; font-family: var(--mono); font-size: 13px;
  }
  textarea { min-height: 140px; resize: vertical; width: 100%; }
  .btn {
    margin-top: 14px; width: 100%; background: var(--accent); color: #fff; border: none;
    padding: 12px 16px; border-radius: 8px; font-weight: 750; font-size: 14px; cursor: pointer;
  }
  .btn:hover { filter: brightness(1.08); }
  .btn-ghost {
    background: transparent; border: 1px solid var(--border); color: var(--text); margin-top: 8px;
  }
  .verdict {
    padding: 14px 16px; border-radius: 10px; margin-bottom: 16px; border: 1px solid var(--border);
  }
  .verdict.reject { background: rgba(232,74,39,0.14); border-color: rgba(232,74,39,0.55); }
  .verdict.pass { background: rgba(16,185,129,0.14); border-color: rgba(16,185,129,0.55); }
  .verdict-title { font-family: var(--mono); font-weight: 800; font-size: 14px; letter-spacing: 0.04em; }
  .kpi-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 16px; }
  .kpi { background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px; padding: 11px; }
  .kpi .k { font-size: 11px; color: var(--muted); font-family: var(--mono); }
  .kpi .v { font-size: 19px; font-weight: 800; font-family: var(--mono); margin-top: 3px; }
  .trap-banner {
    background: rgba(245,158,11,0.14); border: 1px solid rgba(245,158,11,0.5);
    color: #fde68a; padding: 10px 12px; border-radius: 8px; font-size: 12.5px; margin-bottom: 14px;
  }
  .chart-box { background: #0d0c0b; border: 1px solid var(--border); border-radius: 8px; padding: 10px; margin-top: 10px; }
  .pricing { margin-top: 38px; display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; }
  @media (max-width: 920px) { .pricing { grid-template-columns: 1fr; } }
  .tier { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 22px; display: flex; flex-direction: column; justify-content: space-between; }
  .tier.featured { border-color: var(--accent); box-shadow: 0 0 0 1px rgba(232,74,39,0.35); }
  .price { font-size: 30px; font-weight: 850; font-family: var(--mono); margin: 10px 0; }
  .tier ul { list-style: none; margin: 12px 0 18px; font-size: 13.5px; color: var(--muted); }
  .tier li { margin-bottom: 7px; }
  footer { margin-top: 46px; padding-top: 18px; border-top: 1px solid var(--border); font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; flex-wrap: wrap; gap: 10px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <span class="badge">EVOLVEGUARD v${props.appVersion}</span>
      <span>Wall Street Debug</span>
    </div>
    <nav class="nav">
      <a href="${props.hubUrl}" target="_blank" rel="noopener">WallStreetDebug Hub</a>
      <a href="${props.auditHubUrl}" target="_blank" rel="noopener">Q-DSR / SIPS Auditor</a>
      <a href="/api/skill/preview" target="_blank" rel="noopener">Hermes Skill</a>
      <a href="${props.githubRepoUrl}" target="_blank" rel="noopener">GitHub (MIT)</a>
      <a href="https://x.com/SiliconDeskHQ" target="_blank" rel="noopener">@SiliconDeskHQ</a>
      <a href="${props.orcidUrl}" target="_blank" rel="noopener">ORCID · CERN DOIs</a>
    </nav>
  </header>

  <section class="hero">
    <span class="badge">OPENEVOLVE · MAD-EVOLVE · SWARM-EVOLVE · NUMERAI v5.2</span>
    <h1>Stop Evolutionary LLM Search From <span>Manufacturing Fake Alpha</span>.</h1>
    <p>
      Under MAP-Elites and island-model evolution, positive parent-child inheritance <strong>reverses Slepian's inequality</strong>,
      driving heavy-tailed null Sharpe ratios 3×–4× beyond Bailey–López de Prado's static DSR(N). Audit your evolutionary run or CSV backtest in real time.
    </p>
  </section>

  <div class="grid">
    <div class="card">
      <div class="tabs">
        <button class="tab active" id="tab-run">1. Evolutionary Run Audit</button>
        <button class="tab" id="tab-csv">2. Backtest CSV (4-Pillar SIPS∞)</button>
      </div>

      <form id="form-run">
        <div class="form-grid">
          <label>Observed Annualized Sharpe<input type="number" step="0.05" id="sharpe" value="3.40" /></label>
          <label>Sample Size T (bars)<input type="number" id="sampleT" value="252" /></label>
          <label>Generations G<input type="number" id="genG" value="50" /></label>
          <label>Offspring / Gen (λ)<input type="number" id="lam" value="10" /></label>
          <label>MAP-Elites Cells (B)<input type="number" id="cellsB" value="16" /></label>
          <label>Inheritance Correlation (ρ)<input type="number" step="0.01" min="0" max="0.99" id="rho" value="0.90" /></label>
          <label>Tail Regime
            <select id="tailRegime">
              <option value="student_t" selected>Heavy-Tail Student-t (Crypto/Quant)</option>
              <option value="gaussian">Gaussian</option>
            </select>
          </label>
          <label>Student-t Tail Index (ν)<input type="number" step="0.1" min="2.1" max="30" id="nu" value="3.0" /></label>
        </div>
        <button type="submit" class="btn">Run EvolveGuard Theorem 1–2 Audit</button>
        <button type="button" class="btn btn-ghost" id="btn-preset-swarm">Load SwarmEvolve Preset (λ=100, G=25, t₃)</button>
      </form>

      <form id="form-csv" style="display:none;">
        <label style="margin-bottom:10px;">Paste Strategy Daily Returns CSV (1 column or date,return)
          <textarea id="csvInput" placeholder="date,return&#10;2025-01-02,0.0042&#10;..."></textarea>
        </label>
        <button type="submit" class="btn">Run Full 4-Pillar Minimax SIPS∞ Audit</button>
        <button type="button" class="btn btn-ghost" id="btn-sample-cheat">Load Adversarial Single-Spike Cheat Sample</button>
      </form>
    </div>

    <div class="card" id="result-panel">
      <h2>Live Audit Verdict <span class="badge" id="cert-hash">READY</span></h2>
      <div id="verdict-box" class="verdict reject">
        <div class="verdict-title" id="verdict-title">Run an audit to inspect Slepian Reversal & Q-DSR_nu^evo</div>
        <div id="verdict-summary" style="font-size:13px;color:var(--muted);margin-top:4px;">Deterministic edge execution — zero data stored.</div>
      </div>
      <div id="trap-box" class="trap-banner" style="display:none;"></div>
      <div class="kpi-grid" id="kpi-grid">
        <div class="kpi"><div class="k">Q-DSR_ν^evo</div><div class="v" id="k-qdsr">—</div></div>
        <div class="kpi"><div class="k">CRITICAL τ (α=5%)</div><div class="v" id="k-tau">—</div></div>
        <div class="kpi"><div class="k">SLEPIAN REVERSAL</div><div class="v" id="k-slep">—</div></div>
        <div class="kpi"><div class="k">STATIC BLdP NULL</div><div class="v" id="k-stat">—</div></div>
        <div class="kpi"><div class="k">RATCHET CEILING</div><div class="v" id="k-ratch">—</div></div>
        <div class="kpi"><div class="k">MIN SURVIVING SR</div><div class="v" id="k-minsr">—</div></div>
      </div>
      <div class="chart-box">
        <div style="font-family:var(--mono);font-size:11px;color:var(--muted);margin-bottom:6px;">THEOREM 1 LIVE SLEPIAN REVERSAL CURVE (STATIC CORR vs. GENEALOGICAL EVOLUTION)</div>
        <svg id="slepian-svg" viewBox="0 0 520 180" style="width:100%;height:auto;display:block;"></svg>
      </div>
    </div>
  </div>

  <section class="pricing">
    <div class="tier">
      <div>
        <span class="badge">OPEN SCIENCE · MIT</span>
        <div class="price">$0</div>
        <p style="font-size:13px;color:var(--muted);">Core Python evaluator + interactive web audit.</p>
        <ul>
          <li>✓ <code>pip install evolveguard</code> (MIT)</li>
          <li>✓ OpenEvolve drop-in <code>evaluator.py</code></li>
          <li>✓ Numerai v5.2 Era-Purged CV metrics</li>
          <li>✓ CERN Zenodo Preprint + 6 300-DPI proofs</li>
        </ul>
      </div>
      <a class="btn btn-ghost" style="text-align:center;" href="${props.gumroadSubscribeUrl}" target="_blank" rel="noopener">Get Free Quant Briefings</a>
    </div>

    <div class="tier featured">
      <div>
        <span class="badge">WALL STREET DEBUG CLUB PRO</span>
        <div class="price">$29<span style="font-size:14px;color:var(--muted);">/mo</span></div>
        <p style="font-size:13px;color:var(--muted);">Unified recurring pass unlocking EVERY Wall Street Debug auditor & Hermes Skill.</p>
        <ul>
          <li>✓ Unlimited EvolveGuard + Q-DSR/SIPS Pro Audits</li>
          <li>✓ Plug-and-Play <strong>Hermes / Claude / Antigravity Skills</strong></li>
          <li>✓ Numerai Competition-to-Live Auto-Certifier</li>
          <li>✓ Optimal Stopping G* Compute-ROI Guardrail</li>
        </ul>
      </div>
      <a class="btn" style="text-align:center;" href="${props.stripeProUrl}" target="_blank" rel="noopener">Join Club Pro ($29/mo)</a>
    </div>

    <div class="tier">
      <div>
        <span class="badge">QUANT DESK · 5 SEATS + API</span>
        <div class="price">$199<span style="font-size:14px;color:var(--muted);">/mo</span></div>
        <p style="font-size:13px;color:var(--muted);">Production CI/CD anti-overfitting gate for funds, prop desks & agent labs.</p>
        <ul>
          <li>✓ 5 Team Seats + High-Rate Edge JSON API</li>
          <li>✓ Cryptographic SHA-256 Audit Certificates</li>
          <li>✓ Custom OpenEvolve / SwarmEvolve CI Integration</li>
          <li>✓ Direct Priority Technical Advisory</li>
        </ul>
      </div>
      <a class="btn btn-ghost" style="text-align:center;" href="${props.stripeDeskUrl}" target="_blank" rel="noopener">Activate Quant Desk ($199/mo)</a>
    </div>
  </section>

  <footer>
    <span>Fabien Pierret · Independent Researcher · <a href="${props.orcidUrl}" target="_blank" rel="noopener">ORCID 0009-0001-1223-2170</a> · <a href="https://wallstreetdebug.com" target="_blank" rel="noopener">WallStreetDebug Hub</a> · <a href="${props.githubRepoUrl}" target="_blank" rel="noopener">GitHub</a> · <a href="https://x.com/SiliconDeskHQ" target="_blank" rel="noopener">@SiliconDeskHQ</a></span>
    <span>CERN Zenodo DOIs: <a href="https://zenodo.org/records/24608677" target="_blank" rel="noopener">10.5281/zenodo.24608677</a> (EvolveGuard) · 24591062 · 24591340 · 24591378 · 24591422 · <a href="/llms.txt">llms.txt</a></span>
  </footer>
</div>
<script type="module" src="/app.js"></script>
</body>
</html>`;
}
