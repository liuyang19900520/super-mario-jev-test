// Pure Float32Array Multi-Head System One MLP matching src/super_mario_jev/jev/local_neural.py
// Loads exact DAgger-distilled weights exported from weights/system_one_mlp.npz -> web/weights.json

import { LocalFastBackend, formatSystemOneResponse } from "./local_fast.js";

function silu(x) {
  const clamped = Math.max(-20.0, Math.min(20.0, x));
  return x / (1.0 + Math.exp(-clamped));
}

function softmaxArray(arr) {
  let m = arr[0];
  for (let i = 1; i < arr.length; i++) if (arr[i] > m) m = arr[i];
  const out = new Array(arr.length);
  let s = 0.0;
  for (let i = 0; i < arr.length; i++) {
    const e = Math.exp(arr[i] - m);
    out[i] = e;
    s += e;
  }
  for (let i = 0; i < arr.length; i++) out[i] /= s;
  return out;
}

function sigmoid(x) {
  const v = Math.max(-20.0, Math.min(20.0, x));
  return 1.0 / (1.0 + Math.exp(-v));
}

export class LocalNeuralBackend {
  constructor() {
    this.name = "local-neural";
    this.modelName = "system-one-mlp-64x64";
    this._weights = null;
    this._meta = null;
    this._fallback = new LocalFastBackend();

    // Reusable activation scratch buffers -> zero GC allocations per inference
    this._xNorm = new Float32Array(14);
    this._h1 = new Float32Array(64);
    this._h2 = new Float32Array(64);
    this._actLogits = new Float32Array(5);
    this._scoreLogits = new Float32Array(4);
  }

  get hasTrainedWeights() {
    return this._weights !== null;
  }

  get meta() {
    return this._meta;
  }

  loadFromJson(payload) {
    const w = payload.weights;
    this._weights = {
      mean: Float32Array.from(w.mean),
      std: Float32Array.from(w.std),
      W1: Float32Array.from(w.W1), // (14, 64) row-major
      b1: Float32Array.from(w.b1), // (64,)
      W2: Float32Array.from(w.W2), // (64, 64)
      b2: Float32Array.from(w.b2), // (64,)
      W_act: Float32Array.from(w.W_act), // (64, 5)
      b_act: Float32Array.from(w.b_act), // (5,)
      W_noul: Float32Array.from(w.W_noul), // (64, 1)
      b_noul: Float32Array.from(w.b_noul), // (1,)
      W_score: Float32Array.from(w.W_score), // (64, 4)
      b_score: Float32Array.from(w.b_score), // (4,)
    };
    this._meta = {
      model: payload.model || this.modelName,
      totalParams: payload.total_params || 5770,
      source: payload.source || "system_one_mlp.npz",
    };
    this.modelName = this._meta.model;
  }

  async loadUrl(url = "./weights.json") {
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`Failed to fetch MLP weights (${resp.status})`);
    }
    const payload = await resp.json();
    this.loadFromJson(payload);
    return this._meta;
  }

  forward(features) {
    const w = this._weights;
    const xNorm = this._xNorm;
    const h1 = this._h1;
    const h2 = this._h2;

    // Input standardization
    for (let i = 0; i < 14; i++) {
      const v = i < features.length ? features[i] : 0.0;
      xNorm[i] = (v - w.mean[i]) / (w.std[i] + 1e-6);
    }

    // Layer 1: xNorm(14) @ W1(14x64) + b1(64) -> SiLU
    for (let j = 0; j < 64; j++) {
      let acc = w.b1[j];
      for (let i = 0; i < 14; i++) {
        acc += xNorm[i] * w.W1[i * 64 + j];
      }
      h1[j] = silu(acc);
    }

    // Layer 2: h1(64) @ W2(64x64) + b2(64) -> SiLU
    for (let j = 0; j < 64; j++) {
      let acc = w.b2[j];
      for (let i = 0; i < 64; i++) {
        acc += h1[i] * w.W2[i * 64 + j];
      }
      h2[j] = silu(acc);
    }

    // Head 1: Choice (5 actions)
    const actLogits = this._actLogits;
    for (let j = 0; j < 5; j++) {
      let acc = w.b_act[j];
      for (let i = 0; i < 64; i++) {
        acc += h2[i] * w.W_act[i * 5 + j];
      }
      actLogits[j] = acc;
    }

    // Head 2: Noul (must_jump)
    let noulLogit = w.b_noul[0];
    for (let i = 0; i < 64; i++) {
      noulLogit += h2[i] * w.W_noul[i];
    }

    // Head 3: Score (4 ordinal danger levels)
    const scoreLogits = this._scoreLogits;
    for (let j = 0; j < 4; j++) {
      let acc = w.b_score[j];
      for (let i = 0; i < 64; i++) {
        acc += h2[i] * w.W_score[i * 4 + j];
      }
      scoreLogits[j] = acc;
    }

    return {
      actionProbs: softmaxArray(actLogits),
      mustJumpProb: sigmoid(noulLogit),
      dangerProbs: softmaxArray(scoreLogits),
    };
  }

  decide(request) {
    if (!this._weights) {
      const resp = this._fallback.decide(request);
      resp.backend = this.name;
      resp.model = `${this.modelName} (loading-fallback)`;
      return resp;
    }
    const t0 = performance.now();
    const { actionProbs, mustJumpProb, dangerProbs } = this.forward(request.features);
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
