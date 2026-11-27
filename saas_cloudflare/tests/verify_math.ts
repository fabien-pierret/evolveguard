import {
  auditReturnsCsvEdge,
  computeGenealogicalAudit,
  logHammingBallVolume,
  ratchetFixedRhoCeiling,
  ratchetRmsTheory,
  singleBigJumpRadialQuantile,
} from "../src/math/evolveguard.ts";

function assertOk(cond: unknown, msg: string): void {
  if (!cond) throw new Error(`ASSERTION FAILED: ${msg}`);
}

// 1. Exact parity checks against Python EvolveGuard Theorems 1 & 2
const rms50 = ratchetRmsTheory(50, 10, 252);
assertOk(Math.abs(rms50 - 10.305) < 0.05, `Expected ratchet RMS ~10.305, got ${rms50}`);

const cap50 = ratchetFixedRhoCeiling(0.5, 10, 252);
const cap95 = ratchetFixedRhoCeiling(0.95, 10, 252);
assertOk(cap95 > cap50, "Slepian reversal ceiling must increase with rho");

const ham = Math.exp(logHammingBallVolume(10, 2));
assertOk(Math.abs(ham - 56.0) < 1e-9, `Expected Hamming volume 56, got ${ham}`);

const qG = singleBigJumpRadialQuantile(0.05, 40, 10, 252, "gaussian", 100);
const qT3 = singleBigJumpRadialQuantile(0.05, 40, 10, 252, "student_t", 3.0);
assertOk(qT3 > qG, `Student-t3 quantile (${qT3}) must exceed Gaussian (${qG})`);

// 2. False Green Light trap check (MadEvolve Sec. 7 mirage)
const res = computeGenealogicalAudit({
  tStatObserved: 4.5,
  sampleSizeT: 252,
  generationsG: 50,
  offspringLambda: 10,
  mapElitesCellsB: 16,
  inheritanceRho: 0.9,
  tailRegime: "student_t",
  studentNu: 3.0,
});
assertOk(res.naiveStaticPasses === true, "Static DSR(N) must give false pass");
assertOk(res.passesEvoQdsr === false, "EvolveGuard Q-DSR_nu^evo must reject");
assertOk(res.falseGreenLightTrap === true, "False green light trap must trigger");
assertOk(res.slepianReversalDetected === true, "Slepian reversal must be detected");

// 3. Adversarial single-spike CSV check
const lines = ["day,return"];
for (let i = 1; i <= 250; i++) {
  const v = i === 50 || i === 150 || i === 220 ? 0.09 : ((i % 5) - 2) * 0.0005;
  lines.push(`${i},${v}`);
}
const csvRes = auditReturnsCsvEdge(lines.join("\n"), { generationsG: 10, offspringLambda: 5 });
assertOk(csvRes.vetoTriggered === true, "Adversarial single-spike strategy must be vetoed");
assertOk(csvRes.iInvExec > 0.5, `Expected execution/spike fragility > 0.5, got ${csvRes.iInvExec}`);

console.log("ALL EVOLVEGUARD TYPESCRIPT PARITY TESTS PASSED ✓");
