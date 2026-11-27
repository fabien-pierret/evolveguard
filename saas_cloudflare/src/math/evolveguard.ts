/**
 * Exact TypeScript Port of EvolveGuard Theorems 1–4 for Cloudflare Workers Edge Runtime.
 * Zero external runtime dependencies; verified to parity against Python `evolveguard`.
 */

import {
  bldpExpectedMaxGaussian,
  clamp,
  lgamma,
  normalCDF,
  normalISF,
  normalPPF,
  normalSF,
  studentTISF,
  studentTSF,
  studentTTailConstant,
} from "./special.ts";

export type TailRegime = "gaussian" | "student_t";

export interface GenealogicalInput {
  sharpeObserved?: number;
  tStatObserved?: number;
  sampleSizeT: number;
  effectiveDimD?: number;
  annualizationFactor?: number;
  skewness?: number;
  kurtosis?: number;
  generationsG: number;
  offspringLambda: number;
  archiveUpdatesU?: number;
  mapElitesCellsB?: number;
  islandsI?: number;
  inheritanceRho?: number;
  tailRegime?: TailRegime;
  studentNu?: number;
  alpha?: number;
  vaultGated?: boolean;
}

export interface GenealogicalResult {
  observedSharpe: number;
  effectiveZ: number;
  sampleSizeT: number;
  effectiveDimD: number;
  generationsG: number;
  offspringLambda: number;
  totalEvaluationsN: number;
  archiveUpdatesU: number;
  mapElitesCellsB: number;
  islandsI: number;
  inheritanceRho: number;
  tailRegime: TailRegime;
  studentNu: number;
  staticBldpExpectedMax: number;
  ratchetOptExpectedRms: number;
  ratchetFixedRhoCeiling: number;
  slepianReversalRatio: number;
  slepianReversalDetected: boolean;
  logMGenTranscript: number;
  singleBigJumpQAlpha: number;
  qdsrEvoExact: number;
  pValueEvoFwer: number;
  criticalZEvo: number;
  minSurvivingSharpe: number;
  naiveStaticDsrN: number;
  naiveStaticThresholdN: number;
  naiveStaticPasses: boolean;
  passesEvoQdsr: boolean;
  falseGreenLightTrap: boolean;
  iMulEvo: number;
  verdictCode: "CERTIFIED_EVOLVED_SIGNAL" | "BORDERLINE_EVOLUTION" | "GENEALOGICAL_MIRAGE";
  verdictSummary: string;
  slepianCurve: { rhos: number[]; staticMax: number[]; evoCeiling: number[] };
}

export function expectedPosMaxSqAndVarGaussian(lam: number): { m2: number; var2: number } {
  const k = Math.max(1, Math.round(lam));
  if (k === 1) return { m2: 0.5, var2: 1.25 };
  const steps = 1000;
  const dt = 1.0 / steps;
  let m2 = 0.0;
  let m4 = 0.0;
  for (let i = 0; i <= steps; i++) {
    const t = i * dt;
    const oneMinusT = 1.0 - t;
    const oneMinusU = 0.5 * Math.pow(oneMinusT, 4);
    const u = clamp(1.0 - oneMinusU, 0.5, 1.0 - 1e-14);
    const x = normalPPF(u);
    const logPdf = Math.log(k) + (k - 1.0) * Math.log(u);
    const wJac = Math.exp(logPdf) * 2.0 * Math.pow(oneMinusT, 3);
    const weight = i === 0 || i === steps ? 0.5 * dt : dt;
    const x2 = x * x;
    m2 += weight * x2 * wJac;
    m4 += weight * x2 * x2 * wJac;
  }
  const m2Safe = Math.max(0.5, m2);
  return { m2: m2Safe, var2: Math.max(0.05, m4 - m2Safe * m2Safe) };
}

export function expectedMaxGaussianExact(lam: number): number {
  const k = Math.max(1, Math.round(lam));
  if (k === 1) return 0.0;
  const steps = 800;
  const tMin = 1e-5;
  const tMax = 1.0 - 1e-5;
  const dt = (tMax - tMin) / steps;
  let acc = 0.0;
  for (let i = 0; i <= steps; i++) {
    const t = tMin + i * dt;
    const omt = 1.0 - t;
    const a = t * t * t;
    const b = omt * omt * omt;
    const denom = a + b;
    const u = clamp(a / denom, 1e-14, 1.0 - 1e-14);
    const duDt = (3.0 * t * t * omt * omt) / (denom * denom);
    const x = normalPPF(u);
    const integrand = x * k * Math.exp((k - 1.0) * Math.log(u)) * duDt;
    acc += (i === 0 || i === steps ? 0.5 * dt : dt) * integrand;
  }
  return acc;
}

export function ratchetRmsTheory(g: number, lam: number, d: number, rNorm?: number): number {
  const gSafe = Math.max(0, Math.round(g));
  const dSafe = Math.max(3, Math.round(d));
  const r = rNorm === undefined ? Math.sqrt(dSafe) : rNorm;
  const { m2 } = expectedPosMaxSqAndVarGaussian(lam);
  const stepContract = Math.max(0.0, 1.0 - m2 / (dSafe - 1.0));
  const alignSq = 1.0 - (1.0 - 1.0 / dSafe) * Math.pow(stepContract, gSafe);
  return r * Math.sqrt(clamp(alignSq, 0.0, 1.0));
}

export function ratchetFixedRhoCeiling(rho: number, lam: number, d: number, rNorm?: number): number {
  const dSafe = Math.max(3, Math.round(d));
  const rhoC = clamp(rho, 0.0, 0.9999);
  const r = rNorm === undefined ? Math.sqrt(dSafe) : rNorm;
  const muLam = Math.max(expectedMaxGaussianExact(lam), 0.5641895835);
  const ratio = ((1.0 - rhoC) / (1.0 + rhoC)) * ((dSafe - 1.0) / (muLam * muLam));
  return r / Math.sqrt(1.0 + ratio);
}

export function logHammingBallVolume(nEvals: number, uUpdates: number): number {
  const n = Math.max(1, Math.round(nEvals));
  const uCap = clamp(Math.round(uUpdates), 0, n);
  if (uCap === 0) return 0.0;
  if (uCap >= n) return n * Math.log(2.0);
  const logTerms: number[] = [];
  let maxLog = -Infinity;
  const lgN = lgamma(n + 1.0);
  for (let k = 0; k <= uCap; k++) {
    const v = lgN - lgamma(k + 1.0) - lgamma(n - k + 1.0);
    logTerms.push(v);
    if (v > maxLog) maxLog = v;
  }
  let sumExp = 0.0;
  for (const v of logTerms) sumExp += Math.exp(v - maxLog);
  return maxLog + Math.log(sumExp);
}

export function singleBigJumpRadialQuantile(
  alpha: number,
  g: number,
  lam: number,
  d: number,
  tailRegime: TailRegime = "student_t",
  nu = 3.0
): number {
  const dSafe = Math.max(3, Math.round(d));
  const gSafe = Math.max(1, Math.round(g));
  const alphaC = clamp(alpha, 1e-12, 0.49);
  const zA = normalISF(alphaC);

  const { m2, var2 } = expectedPosMaxSqAndVarGaussian(lam);
  const aSq = 1.0 - (1.0 - 1.0 / dSafe) * Math.pow(Math.max(0.0, 1.0 - m2 / (dSafe - 1.0)), gSafe);
  const aG = Math.sqrt(clamp(aSq, 1e-6, 1.0));
  const varLogRem = gSafe * (var2 / ((dSafe - 1.0) * (dSafe - 1.0))) + 2.0 / (dSafe * dSafe);
  const sdA = ((1.0 - aSq) / (2.0 * aG)) * Math.sqrt(varLogRem);

  const meanR = Math.sqrt(dSafe - 0.5);
  const varRGauss = 0.5;
  const sdZGauss = Math.sqrt(aG * aG * varRGauss + meanR * meanR * sdA * sdA + varRGauss * sdA * sdA);
  const qGauss = meanR * aG + zA * sdZGauss;

  if (tailRegime === "gaussian" || nu >= 25.0) return qGauss;

  const nuSafe = Math.max(2.05, nu);
  const cNu = studentTTailConstant(nuSafe);
  const cTilde = cNu * Math.pow((nuSafe - 2.0) / nuSafe, 0.5 * nuSafe);
  const varRHt = nuSafe > 4.2 ? (2.0 + 6.0 / (nuSafe - 4.0)) / 4.0 : 0.5;
  const sdZHt = Math.sqrt(aG * aG * varRHt + meanR * meanR * sdA * sdA + varRHt * sdA * sdA);
  const qBulkHt = meanR * aG + zA * sdZHt;

  const sbjExcessSq = Math.pow((2.0 * dSafe * cTilde) / alphaC, 2.0 / nuSafe);
  const aUpper = Math.min(1.0, aG + 0.5 * zA * sdA);
  const qSbj = aUpper * Math.sqrt(dSafe + sbjExcessSq);
  return Math.max(qGauss, qBulkHt, qSbj);
}

function exactEvtFromLogM(
  x: number,
  logMEff: number,
  regime: TailRegime,
  nu: number
): { qdsr: number; pFwer: number } {
  const lm = Math.max(0.0, logMEff);
  const sf = regime === "gaussian" ? normalSF(x) : studentTSF(x, nu);
  if (sf <= 0.0) return { qdsr: 1.0, pFwer: 0.0 };
  if (sf >= 1.0) return { qdsr: 0.0, pFwer: 1.0 };
  const log1pNegSf = Math.log1p(-sf);
  let logTerm: number;
  if (lm > 650.0) {
    const lnt = lm + Math.log(Math.max(-log1pNegSf, 1e-300));
    if (lnt > 6.5) return { qdsr: 0.0, pFwer: 1.0 };
    logTerm = -Math.exp(lnt);
  } else {
    logTerm = Math.exp(lm) * log1pNegSf;
  }
  if (logTerm < -700.0) return { qdsr: 0.0, pFwer: 1.0 };
  return {
    qdsr: clamp(Math.exp(logTerm), 0.0, 1.0),
    pFwer: clamp(-Math.expm1(logTerm), 0.0, 1.0),
  };
}

function exactEvtThresholdFromLogM(
  alpha: number,
  logMEff: number,
  regime: TailRegime,
  nu: number
): number {
  const alphaC = clamp(alpha, 1e-12, 0.49);
  const lm = Math.max(0.0, logMEff);
  const sfCrit =
    lm > 650.0
      ? Math.max(1e-300, -Math.log1p(-alphaC) * Math.exp(-Math.min(lm, 690.0)))
      : -Math.expm1(Math.log1p(-alphaC) * Math.exp(-lm));
  return regime === "gaussian" ? normalISF(sfCrit) : studentTISF(sfCrit, nu);
}

export function computeGenealogicalAudit(input: GenealogicalInput): GenealogicalResult {
  const tObs = Math.max(10, Math.round(input.sampleSizeT));
  const dEff = clamp(Math.round(input.effectiveDimD ?? tObs), 3, tObs);
  const annFac = Math.max(1.0, input.annualizationFactor ?? 252.0);
  const gGen = Math.max(1, Math.round(input.generationsG));
  const lam = Math.max(1, Math.round(input.offspringLambda));
  const nTotal = gGen * lam;
  const bCells = Math.max(1, Math.round(input.mapElitesCellsB ?? 16));
  const nIslands = Math.max(1, Math.round(input.islandsI ?? 4));
  const rho = clamp(input.inheritanceRho ?? 0.85, 0.0, 0.999);
  const alphaC = clamp(input.alpha ?? 0.05, 1e-9, 0.49);
  const tailRegime: TailRegime = input.tailRegime ?? "student_t";
  const nuC = clamp(input.studentNu ?? 3.0, 2.05, 100.0);
  const vaultGated = Boolean(input.vaultGated);
  const uUpd =
    input.archiveUpdatesU !== undefined
      ? clamp(Math.round(input.archiveUpdatesU), 0, nTotal)
      : Math.max(1, Math.min(nTotal, vaultGated ? Math.round(Math.sqrt(gGen)) : gGen));

  let annSr: number;
  let effZ: number;
  let srSe: number;
  if (input.sharpeObserved !== undefined) {
    annSr = input.sharpeObserved;
    const perSr = annSr / Math.sqrt(annFac);
    const skew = input.skewness ?? 0.0;
    const kurt = Math.max(1.0, input.kurtosis ?? 3.0);
    const rawVarFac = 1.0 - skew * perSr + 0.25 * (kurt - 1.0) * perSr * perSr;
    srSe = Math.sqrt(Math.max(0.05, rawVarFac)) / Math.sqrt(tObs - 1.0);
    effZ = perSr / srSe;
  } else {
    effZ = input.tStatObserved ?? 0.0;
    srSe = 1.0 / Math.sqrt(tObs - 1.0);
    annSr = effZ * srSe * Math.sqrt(annFac);
  }

  const staticMax = bldpExpectedMaxGaussian(nTotal);
  const ratchetOpt = ratchetRmsTheory(gGen, lam, dEff);
  const ratchetCap = ratchetFixedRhoCeiling(rho, lam, dEff);
  const ratchetRealized = rho < 0.995 ? Math.min(ratchetOpt, Math.max(staticMax, ratchetCap)) : ratchetOpt;
  const slepianRatio = ratchetRealized / Math.max(staticMax, 1e-6);
  const slepianRev = rho > 0.0 && slepianRatio > 1.05;

  let logMTranscript = logHammingBallVolume(nTotal, uUpd) + Math.log(bCells);
  if (nIslands > 1 && !vaultGated) logMTranscript += Math.log(nIslands);

  const logMStatic = Math.log(Math.max(1, nTotal));
  const logMRatchetEq = 0.5 * ratchetRealized * ratchetRealized + Math.log(bCells);
  const logMEff = vaultGated
    ? Math.max(logMStatic, Math.min(logMTranscript, 0.5 * dEff + Math.log(bCells)))
    : Math.max(logMStatic, Math.min(logMTranscript, logMRatchetEq));

  const sbjQ = singleBigJumpRadialQuantile(alphaC, gGen, lam, dEff, tailRegime, nuC);
  const treeEvt = exactEvtFromLogM(effZ, logMEff, tailRegime, nuC);
  const critTree = exactEvtThresholdFromLogM(alphaC, logMEff, tailRegime, nuC);

  let critExact: number;
  let qdsrExact: number;
  let pFwer: number;

  if (vaultGated) {
    critExact = critTree;
    qdsrExact = treeEvt.qdsr;
    pFwer = treeEvt.pFwer;
  } else {
    const critStaticHt = exactEvtThresholdFromLogM(alphaC, logMStatic, tailRegime, nuC);
    critExact = Math.max(
      critStaticHt,
      critTree > sbjQ * 1.5 ? Math.min(critTree, sbjQ) : Math.max(critTree, sbjQ)
    );
    if (critExact === sbjQ && sbjQ >= critStaticHt) {
      const aG = ratchetRmsTheory(gGen, lam, dEff, 1.0);
      let pRad = 1.0;
      if (aG > 1e-6 && effZ > 0.0) {
        const rReq = effZ / aG;
        const pG = normalSF((rReq - Math.sqrt(dEff)) * Math.sqrt(2.0));
        if (tailRegime === "gaussian" || nuC >= 25.0) {
          pRad = pG;
        } else {
          const cTilde = studentTTailConstant(nuC) * Math.pow((nuC - 2.0) / nuC, 0.5 * nuC);
          const exSq = rReq * rReq - dEff;
          pRad = exSq <= 0 ? 1.0 : Math.min(1.0, Math.max(pG, 2.0 * dEff * cTilde * Math.pow(exSq, -0.5 * nuC)));
        }
      }
      const statEvt = exactEvtFromLogM(effZ, logMStatic, tailRegime, nuC);
      pFwer = Math.min(1.0, Math.max(pRad, 1.0 - statEvt.qdsr));
      qdsrExact = Math.max(0.0, 1.0 - pFwer);
    } else {
      pFwer = treeEvt.pFwer;
      qdsrExact = treeEvt.qdsr;
    }
  }

  const minSurvSr = critExact * srSe * Math.sqrt(annFac);
  const naiveDsrN = normalCDF(effZ - staticMax);
  const naiveTauN = exactEvtThresholdFromLogM(alphaC, logMStatic, "gaussian", 100.0);
  const naivePasses = effZ > naiveTauN;
  const passesEvo = effZ > critExact && qdsrExact >= 1.0 - alphaC;
  const falseGreen = !passesEvo && (naivePasses || naiveDsrN > 1.0 - alphaC);
  const iMulEvo = clamp(1.0 - qdsrExact, 0.0, 1.0);

  const tailLabel = tailRegime === "student_t" ? `Student-t(${nuC.toFixed(1)})` : "Gaussian";
  let verdictCode: GenealogicalResult["verdictCode"];
  let verdictSummary: string;
  if (passesEvo) {
    verdictCode = "CERTIFIED_EVOLVED_SIGNAL";
    verdictSummary = `Evolved z = ${effZ.toFixed(2)} clears the genealogical ${tailLabel} threshold (${critExact.toFixed(2)}) across G=${gGen}, λ=${lam}, B=${bCells}.`;
  } else if (qdsrExact >= 0.7) {
    verdictCode = "BORDERLINE_EVOLUTION";
    verdictSummary = `Evolved z = ${effZ.toFixed(2)} falls below genealogical ${tailLabel} threshold ${critExact.toFixed(2)} (Slepian reversal ${slepianRatio.toFixed(2)}×).`;
  } else {
    verdictCode = "GENEALOGICAL_MIRAGE";
    verdictSummary =
      `Evolved z = ${effZ.toFixed(2)} is indistinguishable from adaptive genealogical noise (${tailLabel} critical τ = ${critExact.toFixed(2)}).` +
      (falseGreen ? " CRITICAL TRAP: Static DSR(N) gave a FALSE GREEN LIGHT!" : "");
  }

  // Generate interactive Slepian Reversal chart series for UI
  const rhos = [0.0, 0.2, 0.4, 0.6, 0.75, 0.85, 0.92, 0.96, 0.98];
  const staticMaxSeries = rhos.map((r) => bldpExpectedMaxGaussian(Math.max(1.0, Math.pow(nTotal, 1.0 - r))) * Math.sqrt(1.0 - 0.35 * r));
  const evoCeilingSeries = rhos.map((r) =>
    r === 0 ? staticMax : Math.min(ratchetOpt, ratchetFixedRhoCeiling(r, lam, dEff))
  );

  return {
    observedSharpe: annSr,
    effectiveZ: effZ,
    sampleSizeT: tObs,
    effectiveDimD: dEff,
    generationsG: gGen,
    offspringLambda: lam,
    totalEvaluationsN: nTotal,
    archiveUpdatesU: uUpd,
    mapElitesCellsB: bCells,
    islandsI: nIslands,
    inheritanceRho: rho,
    tailRegime,
    studentNu: nuC,
    staticBldpExpectedMax: staticMax,
    ratchetOptExpectedRms: ratchetOpt,
    ratchetFixedRhoCeiling: ratchetCap,
    slepianReversalRatio: slepianRatio,
    slepianReversalDetected: slepianRev,
    logMGenTranscript: logMTranscript,
    singleBigJumpQAlpha: sbjQ,
    qdsrEvoExact: qdsrExact,
    pValueEvoFwer: pFwer,
    criticalZEvo: critExact,
    minSurvivingSharpe: minSurvSr,
    naiveStaticDsrN: naiveDsrN,
    naiveStaticThresholdN: naiveTauN,
    naiveStaticPasses: naivePasses,
    passesEvoQdsr: passesEvo,
    falseGreenLightTrap: falseGreen,
    iMulEvo,
    verdictCode,
    verdictSummary,
    slepianCurve: { rhos, staticMax: staticMaxSeries, evoCeiling: evoCeilingSeries },
  };
}

export interface FullSipsResult {
  iMulEvo: number;
  iOodCpcv: number;
  iInvExec: number;
  iColArch: number;
  sipsInfinityEvo: number;
  sipsLinearAverage: number;
  linearBlindnessExposed: boolean;
  vetoTriggered: boolean;
  certifiedFitness: number;
  purgedOosSharpe: number;
  dominantPillar: string;
  verdictCode: "CERTIFIED_ELITE" | "VETO_REJECTED";
  verdictSummary: string;
  genealogical: GenealogicalResult;
}

export function auditReturnsCsvEdge(
  csvText: string,
  params: Partial<GenealogicalInput> = {}
): FullSipsResult {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);
  const vals: number[] = [];
  for (const line of lines) {
    const parts = line.split(/[,\t;]/).map((s) => s.trim());
    // Take rightmost numeric token per row (handles `date,return` or single-column CSV)
    for (let j = parts.length - 1; j >= 0; j--) {
      const v = Number(parts[j]);
      if (Number.isFinite(v) && parts[j] !== "") {
        vals.push(v);
        break;
      }
    }
  }
  if (vals.length < 20) {
    throw new Error("CSV must contain at least 20 numeric strategy return periods.");
  }

  const ann = params.annualizationFactor ?? 252.0;
  const meanOf = (a: number[]) => a.reduce((s, x) => s + x, 0) / a.length;
  const stdOf = (a: number[]) => {
    const m = meanOf(a);
    let ss = 0;
    for (const x of a) ss += (x - m) * (x - m);
    return Math.sqrt(ss / Math.max(1, a.length - 1));
  };
  const srOf = (a: number[]) => {
    if (a.length < 4) return 0;
    const sd = stdOf(a);
    return sd > 1e-12 ? Math.sqrt(ann) * (meanOf(a) / sd) : 0;
  };

  const baseSr = srOf(vals);
  const m = meanOf(vals);
  const sd = stdOf(vals);
  let m3 = 0;
  let m4 = 0;
  for (const x of vals) {
    const z = (x - m) / Math.max(sd, 1e-12);
    m3 += z * z * z;
    m4 += z * z * z * z;
  }
  const skew = m3 / vals.length;
  const kurt = Math.max(1.0, m4 / vals.length);

  // Pillar 1: Genealogical Heavy-Tail Q-DSR_nu^evo
  const gen = computeGenealogicalAudit({
    sharpeObserved: baseSr,
    sampleSizeT: vals.length,
    annualizationFactor: ann,
    skewness: skew,
    kurtosis: kurt,
    generationsG: params.generationsG ?? 50,
    offspringLambda: params.offspringLambda ?? 10,
    mapElitesCellsB: params.mapElitesCellsB ?? 16,
    islandsI: params.islandsI ?? 4,
    inheritanceRho: params.inheritanceRho ?? 0.85,
    tailRegime: params.tailRegime ?? (kurt > 4.2 ? "student_t" : "gaussian"),
    studentNu: params.studentNu ?? (kurt > 4.2 ? clamp(4.0 + 6.0 / (kurt - 3.0), 2.5, 12.0) : 30.0),
    alpha: params.alpha ?? 0.05,
    vaultGated: params.vaultGated ?? false,
  });

  // Pillar 2: Purged Chronological Walk-Forward Collapse
  const purge = 5;
  const splitPt = Math.floor(vals.length * 0.65);
  const earlySr = srOf(vals.slice(0, Math.max(5, splitPt - purge)));
  const recentSr = srOf(vals.slice(splitPt));
  const blockSize = Math.floor(vals.length / 4);
  const foldSrs = [0, 1, 2, 3].map((k) => srOf(vals.slice(k * blockSize, (k + 1) * blockSize)));
  const pboNeg = foldSrs.filter((s) => s <= 0).length / foldSrs.length;
  const degrad = earlySr > 1e-6 ? clamp((earlySr - recentSr) / (Math.abs(earlySr) + 0.5), 0.0, 1.0) : 1.0;
  const regimeBreak = earlySr > 0.5 && recentSr <= 0.0 ? clamp(degrad, 0.65, 1.0) : degrad * 0.6;
  const iOod = clamp(Math.max(degrad, pboNeg, regimeBreak), 0.0, 1.0);

  // Pillar 3: Execution & Top-1% Outlier Removal Invariance
  const sorted = [...vals].sort((a, b) => a - b);
  const nDrop = Math.max(1, Math.ceil(0.01 * vals.length));
  const srNoTop1 = srOf(sorted.slice(0, Math.max(4, vals.length - nDrop)));
  const srSlip2 = srOf(vals.map((v) => v - 0.0005));
  const worstStress = Math.min(srNoTop1, srSlip2);
  const iInv = baseSr <= 1e-6 ? 1.0 : clamp((baseSr - worstStress) / (Math.abs(baseSr) + 1e-6), 0.0, 1.0);

  // Pillar 4: Berkson Abstention / Manski-Rosenbaum Collider Bound
  const activeVals = vals.filter((v) => Math.abs(v) > 1e-10);
  const activeFrac = activeVals.length / vals.length;
  const gamma = 1.5;
  const pi = activeFrac >= 0.98 ? 0.995 : clamp(activeFrac, 0.02, 0.98);
  const invOdds = (1.0 - pi) / pi;
  const wMinus = 1.0 + invOdds / gamma;
  const wPlus = 1.0 + gamma * invOdds;
  const nPos = activeVals.filter((v) => v > 0).length;
  const nNeg = activeVals.length - nPos;
  const thetaRaw = activeVals.length > 0 ? (0.5 * nPos - 0.5 * nNeg) / activeVals.length : 0.0;
  const thetaLow =
    activeVals.length > 0 ? (0.5 * nPos * wMinus - 0.5 * nNeg * wPlus) / (nPos * wMinus + nNeg * wPlus) : -0.5;
  const thetaHigh =
    activeVals.length > 0 ? (0.5 * nPos * wPlus - 0.5 * nNeg * wMinus) / (nPos * wPlus + nNeg * wMinus) : 0.5;
  const denom = Math.max(Math.abs(thetaRaw), 0.05) + 1e-6;
  let iCol = clamp(Math.max(Math.abs(thetaRaw - thetaLow), Math.abs(thetaRaw - thetaHigh)) / denom, 0.0, 1.0);
  if (activeFrac < 0.2) iCol = Math.max(iCol, 0.5 + 0.5 * ((0.2 - activeFrac) / 0.2));

  const pillars: Array<[string, number]> = [
    ["I_mul^evo (Genealogical Multiplicity)", gen.iMulEvo],
    ["I_OOD^CPCV (Purged Walk-Forward)", iOod],
    ["I_inv^exec (Execution & Outlier Fragility)", iInv],
    ["I_col^arch (Manski-Rosenbaum Selection)", iCol],
  ];
  const sipsInf = Math.max(...pillars.map((p) => p[1]));
  const sipsLin = pillars.reduce((s, p) => s + p[1], 0) / 4.0;
  const dom = pillars.reduce((a, b) => (b[1] > a[1] ? b : a));
  const veto = sipsInf > 0.5 || !gen.passesEvoQdsr;
  const linBlind = veto && sipsLin <= 0.5;
  const certifiedFitness = veto ? -sipsInf : recentSr * (1.0 - sipsInf);

  return {
    iMulEvo: gen.iMulEvo,
    iOodCpcv: iOod,
    iInvExec: iInv,
    iColArch: iCol,
    sipsInfinityEvo: sipsInf,
    sipsLinearAverage: sipsLin,
    linearBlindnessExposed: linBlind,
    vetoTriggered: veto,
    certifiedFitness,
    purgedOosSharpe: recentSr,
    dominantPillar: dom[0],
    verdictCode: veto ? "VETO_REJECTED" : "CERTIFIED_ELITE",
    verdictSummary: veto
      ? `VETO REJECTED: SIPS_inf^evo = ${sipsInf.toFixed(3)} driven by ${dom[0]} (${dom[1].toFixed(3)}).` +
        (linBlind ? ` LINEAR BLINDNESS EXPOSED: average (${sipsLin.toFixed(3)}) would have passed!` : "")
      : `CERTIFIED ELITE: Purged OOS Sharpe = ${recentSr.toFixed(2)}, SIPS_inf^evo = ${sipsInf.toFixed(3)} <= 0.50.`,
    genealogical: gen,
  };
}
