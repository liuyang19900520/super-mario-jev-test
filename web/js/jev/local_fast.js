// Deterministic calibrated probabilistic System One baseline matching src/super_mario_jev/jev/local_fast.py

import { ACTION_CHOICES, DANGER_LEVELS } from "./schema.js";

function softmax(logits) {
  let m = logits[0];
  for (let i = 1; i < logits.length; i++) if (logits[i] > m) m = logits[i];
  const exps = new Array(logits.length);
  let sum = 0.0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - m);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < logits.length; i++) exps[i] /= sum;
  return exps;
}

function sigmoid(x) {
  const v = Math.max(-20.0, Math.min(20.0, x));
  return 1.0 / (1.0 + Math.exp(-v));
}

export class LocalFastBackend {
  constructor() {
    this.name = "local-fast";
    this.modelName = "system-one-calibrated-v1";
  }

  evaluateFeatures(features) {
    const f = features.length >= 14 ? features : [...features, ...new Array(14 - features.length).fill(0)];
    const onGround = f[0] > 0.5;
    const vx = f[1];
    const vy = f[2];
    const obsDist = f[3] * 10.0;
    const obsH = f[4] * 6.0;
    const pitDist = f[5] * 10.0;
    const pitW = f[6] * 5.0;
    const enemyDist = f[7] * 10.0;
    const enemyDy = f[8];
    const enemyApproach = f[9];
    const stuck = f[10] > 0.5;
    const overheadLow = f[11] > 0.5;
    const flagDist = f[12] * 12.0;

    const logits = [2.2, -1.5, -1.5, -2.5, -3.5];
    let jumpLogit = -3.0;
    let dangerRaw = 0.15;

    // 1. Flagpole sprint
    if (flagDist < 2.2 && onGround && obsDist > 1.5 && pitDist > 2.0) {
      logits[2] += 4.2;
      jumpLogit = Math.max(jumpLogit, 2.2);
    }

    // 2. Stuck at tall wall
    if (stuck && obsH >= 2.3 && onGround) {
      logits[4] += 7.8;
      logits[0] -= 2.5;
      dangerRaw = Math.max(dangerRaw, 1.8);
    }

    // 3. Pit ahead
    const pitTrigger = 1.65 + Math.max(0.0, vx) * 0.85;
    if (pitDist < pitTrigger) {
      const urgency = Math.max(0.0, (pitTrigger - pitDist) / Math.max(0.4, pitTrigger));
      logits[2] += 6.8 + 2.0 * urgency;
      logits[0] -= 3.0;
      jumpLogit = Math.max(jumpLogit, 4.0);
      dangerRaw = Math.max(dangerRaw, 2.5 + 0.5 * Math.min(1.0, pitW / 3.0));
    } else if (pitDist < 3.6) {
      dangerRaw = Math.max(dangerRaw, 1.1);
    }

    // 4. Solid obstacle
    const obsTrigger = (obsH <= 1.6 ? 1.85 : 2.55) + Math.max(0.0, vx) * 0.55;
    if (obsH > 0.35 && obsDist < obsTrigger) {
      if (obsH >= 2.2) {
        logits[2] += 6.2;
        jumpLogit = Math.max(jumpLogit, 3.6);
        dangerRaw = Math.max(dangerRaw, 2.0);
      } else {
        logits[1] += 5.4;
        logits[2] += 3.2;
        jumpLogit = Math.max(jumpLogit, 2.8);
        dangerRaw = Math.max(dangerRaw, 1.4);
      }
      logits[0] -= 2.2;
    } else if (obsH > 0.35 && obsDist < 4.0) {
      dangerRaw = Math.max(dangerRaw, 0.9);
    }

    // 5. Ground enemy threat
    const enemySameBand = enemyDy > -0.65 && enemyDy < 0.75;
    let baseEnmTrig = enemyApproach > 0.5 ? 2.1 : 1.7;
    if (overheadLow) baseEnmTrig -= 0.45;
    const enemyTrigger = baseEnmTrig + Math.max(0.0, vx) * 0.45;

    if (enemySameBand && enemyDist < enemyTrigger) {
      if (!onGround && vy > 0.15 && enemyDist > 0.35 && enemyDist < 1.65) {
        logits[3] += 6.2;
        logits[4] += 3.0;
        dangerRaw = Math.max(dangerRaw, 2.7);
      } else {
        if (enemyDist < 0.9 && onGround && obsDist < 2.2) {
          logits[2] += 6.6;
        } else if (pitDist < 4.0) {
          logits[2] += 6.4;
        } else if (overheadLow) {
          logits[1] += 6.8;
        } else {
          logits[1] += 5.9;
          logits[2] += 3.4;
        }
        logits[0] -= 2.8;
        jumpLogit = Math.max(jumpLogit, 3.8);
        dangerRaw = Math.max(dangerRaw, enemyDist < 1.3 ? 2.6 : 2.0);
      }
    } else if (enemySameBand && enemyDist < 4.5) {
      dangerRaw = Math.max(dangerRaw, 1.2);
    }

    // 6. Airborne behavior
    if (!onGround) {
      if (vy < 0.0 && (pitDist < 3.5 || (obsH >= 2.0 && obsDist < 3.0))) {
        logits[2] += 4.8;
        jumpLogit = Math.max(jumpLogit, 2.0);
      } else if (vy > 0.2 && enemySameBand && enemyDist > 0.45 && enemyDist < 1.55) {
        logits[3] += 5.2;
        logits[0] -= 1.8;
      } else if (vy > 0.15 && enemyDist < 0.8 && enemyDy > 0.05) {
        logits[0] += 3.2;
      } else {
        logits[0] += 2.6;
        logits[3] += 0.8;
      }
    }

    const actionProbs = softmax(logits);
    const mustJumpProb = sigmoid(jumpLogit);
    const dLogits = [0, 1, 2, 3].map((lvl) => -((lvl - dangerRaw) ** 2) * 2.8);
    const dangerProbs = softmax(dLogits);
    return { actionProbs, mustJumpProb, dangerProbs };
  }

  decide(request) {
    const t0 = performance.now();
    const { actionProbs, mustJumpProb, dangerProbs } = this.evaluateFeatures(request.features);
    return formatSystemOneResponse({
      backend: this.name,
      model: this.modelName,
      actionProbs,
      mustJumpProb,
      dangerProbs,
      request,
      latencyMs: performance.now() - t0,
    });
  }
}

export function formatSystemOneResponse({
  backend,
  model,
  actionProbs,
  mustJumpProb,
  dangerProbs,
  request,
  latencyMs,
  cached = false,
}) {
  const probMap = {};
  let bestIdx = 0;
  for (let i = 0; i < ACTION_CHOICES.length; i++) {
    probMap[ACTION_CHOICES[i]] = Number(actionProbs[i]);
    if (actionProbs[i] > actionProbs[bestIdx]) bestIdx = i;
  }
  const bestAction = ACTION_CHOICES[bestIdx];
  const conf = Number(actionProbs[bestIdx]);

  let scoreVal = 0.0;
  let scoreConf = 0.0;
  const scoreLegend = {};
  const scoreProbMap = {};
  for (let i = 0; i < DANGER_LEVELS.length; i++) {
    const p = Number(dangerProbs[i]);
    scoreVal += i * p;
    if (p > scoreConf) scoreConf = p;
    scoreLegend[String(i)] = DANGER_LEVELS[i];
    scoreProbMap[String(i)] = p;
  }

  const hazardBox = request.detectedBoxes?.primary_hazard
    ? { type: "box", label: "primary_hazard", box: request.detectedBoxes.primary_hazard }
    : null;

  return {
    backend,
    model,
    action: {
      type: "choice",
      choice: bestAction,
      probabilities: probMap,
      confidence: conf,
    },
    must_jump: {
      type: "noul",
      noul: Number(mustJumpProb),
    },
    danger_level: {
      type: "score",
      score: scoreVal,
      legend: scoreLegend,
      probabilities: scoreProbMap,
      confidence: scoreConf,
    },
    hazard_box: hazardBox,
    latencyMs,
    inputTokens: Math.max(1, request.state.split(/\s+/).length * 2),
    cached,
    cacheKey: request.cacheKey,
  };
}
