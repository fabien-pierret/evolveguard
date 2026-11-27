/**
 * Interactive browser client for EvolveGuard (`evolve.wallstreetdebug.com`).
 */

const $ = <T extends Element = HTMLElement>(id: string) => document.getElementById(id) as unknown as T;

function renderSlepianSvg(curve: { rhos: number[]; staticMax: number[]; evoCeiling: number[] }) {
  const svg = $<SVGSVGElement>("slepian-svg");
  const W = 520;
  const H = 180;
  const padL = 42;
  const padR = 16;
  const padT = 14;
  const padB = 28;
  const maxY = Math.max(...curve.evoCeiling, ...curve.staticMax, 5.0) * 1.1;

  const mapX = (rho: number) => padL + rho * (W - padL - padR);
  const mapY = (val: number) => H - padB - (val / maxY) * (H - padT - padB);

  const evoPts = curve.rhos.map((r, i) => `${mapX(r).toFixed(1)},${mapY(curve.evoCeiling[i]).toFixed(1)}`).join(" ");
  const stPts = curve.rhos.map((r, i) => `${mapX(r).toFixed(1)},${mapY(curve.staticMax[i]).toFixed(1)}`).join(" ");

  svg.innerHTML = `
    <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#33302b" />
    <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#33302b" />
    <polyline fill="none" stroke="#10b981" stroke-width="2.2" stroke-dasharray="5,4" points="${stPts}" />
    <polyline fill="none" stroke="#e84a27" stroke-width="2.8" points="${evoPts}" />
    <text x="${padL + 6}" y="${padT + 10}" fill="#e84a27" font-family="monospace" font-size="10">Genealogical Evolution (rises with ρ)</text>
    <text x="${padL + 6}" y="${padT + 24}" fill="#10b981" font-family="monospace" font-size="10">Static Catalog Slepian Bound (drops with ρ)</text>
    <text x="${W / 2}" y="${H - 6}" text-anchor="middle" fill="#a69f93" font-family="monospace" font-size="10">Parent-Child Inheritance Correlation ρ (0.0 → 0.98)</text>
    <text x="${padL - 6}" y="${padT + 8}" text-anchor="end" fill="#a69f93" font-family="monospace" font-size="10">${maxY.toFixed(1)}</text>
    <text x="${padL - 6}" y="${H - padB}" text-anchor="end" fill="#a69f93" font-family="monospace" font-size="10">0</text>
  `;
}

async function runParamAudit() {
  const payload = {
    sharpeObserved: Number($<HTMLInputElement>("sharpe").value),
    sampleSizeT: Number($<HTMLInputElement>("sampleT").value),
    generationsG: Number($<HTMLInputElement>("genG").value),
    offspringLambda: Number($<HTMLInputElement>("lam").value),
    mapElitesCellsB: Number($<HTMLInputElement>("cellsB").value),
    inheritanceRho: Number($<HTMLInputElement>("rho").value),
    tailRegime: $<HTMLSelectElement>("tailRegime").value,
    studentNu: Number($<HTMLInputElement>("nu").value),
  };

  const resp = await fetch("/api/audit/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await resp.json();
  if (!data.ok) {
    alert(data.error || "Audit failed");
    return;
  }
  const r = data.result;
  $("cert-hash").textContent = `SHA256:${String(data.certificateSha256).slice(0, 12)}`;
  const vbox = $("verdict-box");
  vbox.className = `verdict ${r.passesEvoQdsr ? "pass" : "reject"}`;
  $("verdict-title").textContent = r.verdictCode;
  $("verdict-summary").textContent = r.verdictSummary;

  const tbox = $("trap-box");
  if (r.falseGreenLightTrap) {
    tbox.style.display = "block";
    tbox.textContent = `FALSE GREEN LIGHT EXPOSED: Static Gaussian DSR(N=${r.totalEvaluationsN}) passed (τ=${r.naiveStaticThresholdN.toFixed(2)}), while EvolveGuard requires τ=${r.criticalZEvo.toFixed(2)}.`;
  } else {
    tbox.style.display = "none";
  }

  $("k-qdsr").textContent = `${(100 * r.qdsrEvoExact).toFixed(1)}%`;
  $("k-tau").textContent = r.criticalZEvo.toFixed(2);
  $("k-slep").textContent = `${r.slepianReversalRatio.toFixed(2)}×`;
  $("k-stat").textContent = r.staticBldpExpectedMax.toFixed(2);
  $("k-ratch").textContent = r.ratchetFixedRhoCeiling.toFixed(2);
  $("k-minsr").textContent = r.minSurvivingSharpe.toFixed(2);
  renderSlepianSvg(r.slepianCurve);
}

async function runCsvAudit() {
  const csvText = $<HTMLTextAreaElement>("csvInput").value;
  const resp = await fetch("/api/audit/csv", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      csvText,
      params: {
        generationsG: Number($<HTMLInputElement>("genG").value),
        offspringLambda: Number($<HTMLInputElement>("lam").value),
        inheritanceRho: Number($<HTMLInputElement>("rho").value),
      },
    }),
  });
  const data = await resp.json();
  if (!data.ok) {
    alert(data.error || "CSV audit failed");
    return;
  }
  const r = data.result;
  $("cert-hash").textContent = `SHA256:${String(data.certificateSha256).slice(0, 12)}`;
  const vbox = $("verdict-box");
  vbox.className = `verdict ${r.vetoTriggered ? "reject" : "pass"}`;
  $("verdict-title").textContent = `${r.verdictCode} (SIPS∞ = ${r.sipsInfinityEvo.toFixed(3)})`;
  $("verdict-summary").textContent = r.verdictSummary;

  const tbox = $("trap-box");
  if (r.linearBlindnessExposed) {
    tbox.style.display = "block";
    tbox.textContent = `THEOREM 3 LINEAR BLINDNESS EXPOSED: Linear average score (${r.sipsLinearAverage.toFixed(3)} ≤ 0.50) would have certified this mutant, but Minimax SIPS∞ vetoed ${r.dominantPillar}!`;
  } else {
    tbox.style.display = "none";
  }
  $("k-qdsr").textContent = `${(100 * r.genealogical.qdsrEvoExact).toFixed(1)}%`;
  $("k-tau").textContent = r.genealogical.criticalZEvo.toFixed(2);
  $("k-slep").textContent = `${r.genealogical.slepianReversalRatio.toFixed(2)}×`;
  $("k-stat").textContent = r.iOodCpcv.toFixed(2) + " OOD";
  $("k-ratch").textContent = r.iInvExec.toFixed(2) + " INV";
  $("k-minsr").textContent = r.iColArch.toFixed(2) + " COL";
  renderSlepianSvg(r.genealogical.slepianCurve);
}

// Wire tabs & presets
$("tab-run").addEventListener("click", () => {
  $("tab-run").classList.add("active");
  $("tab-csv").classList.remove("active");
  $("form-run").style.display = "block";
  $("form-csv").style.display = "none";
});
$("tab-csv").addEventListener("click", () => {
  $("tab-csv").classList.add("active");
  $("tab-run").classList.remove("active");
  $("form-csv").style.display = "block";
  $("form-run").style.display = "none";
});
$("form-run").addEventListener("submit", (e) => {
  e.preventDefault();
  void runParamAudit();
});
$("form-csv").addEventListener("submit", (e) => {
  e.preventDefault();
  void runCsvAudit();
});
$("btn-preset-swarm").addEventListener("click", () => {
  $<HTMLInputElement>("sharpe").value = "5.80";
  $<HTMLInputElement>("genG").value = "25";
  $<HTMLInputElement>("lam").value = "100";
  $<HTMLInputElement>("cellsB").value = "32";
  $<HTMLInputElement>("rho").value = "0.94";
  $<HTMLInputElement>("nu").value = "3.0";
  void runParamAudit();
});
$("btn-sample-cheat").addEventListener("click", () => {
  const rows = ["day,return"];
  for (let i = 1; i <= 250; i++) {
    const spike = i === 40 || i === 120 || i === 200 ? 0.095 : ((i % 7) - 3) * 0.0004;
    rows.push(`${i},${spike.toFixed(5)}`);
  }
  $<HTMLTextAreaElement>("csvInput").value = rows.join("\n");
  void runCsvAudit();
});

// Auto-run default audit on load
void runParamAudit();
