// Optional BYO Local Ollama `/v1/systemone` Browser Client matching src/super_mario_jev/jev/ollama_backend.py
// Connects directly from the visitor's browser to their OWN local Ollama (`http://localhost:11434/v1/systemone`),
// with quantized tactical-state LRU caching and clean timeout/CORS diagnostics. Zero server cost!

import { ACTION_CHOICES, DANGER_LEVELS } from "./schema.js";

export class OllamaSystemOneBackend {
  constructor({
    baseUrl = "http://localhost:11434",
    model = "tev1:0.8b",
    timeoutMs = 8000,
    cacheSize = 256,
  } = {}) {
    this.name = "ollama";
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.modelName = model;
    this.timeoutMs = timeoutMs;
    this.cacheSize = cacheSize;
    this._cache = new Map();
    this.liveCalls = 0;
    this.cacheHits = 0;
  }

  configure({ baseUrl, model }) {
    if (baseUrl !== undefined) {
      const cleaned = baseUrl.trim().replace(/\/+$/, "");
      if (cleaned && cleaned !== this.baseUrl) {
        this.baseUrl = cleaned;
        this._cache.clear();
      }
    }
    if (model !== undefined) {
      const cleaned = model.trim();
      if (cleaned && cleaned !== this.modelName) {
        this.modelName = cleaned;
        this._cache.clear();
      }
    }
  }

  clearCache() {
    this._cache.clear();
    this.liveCalls = 0;
    this.cacheHits = 0;
  }

  async testConnection() {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 3000);
    try {
      const resp = await fetch(`${this.baseUrl}/api/tags`, {
        method: "GET",
        signal: controller.signal,
      });
      if (!resp.ok) {
        return { ok: false, message: `HTTP ${resp.status} from ${this.baseUrl}/api/tags`, models: [] };
      }
      const data = await resp.json();
      const models = (data.models || []).map((m) => m.name).filter(Boolean);
      const base = this.modelName.split(":")[0];
      const hasTarget = models.some((m) => m === this.modelName || m === base || m.startsWith(`${base}:`));
      return {
        ok: true,
        hasTarget,
        models,
        message: hasTarget
          ? `Connected! Found ${this.modelName} (${models.length} local models).`
          : `Connected to Ollama, but "${this.modelName}" not found. Run: ollama pull ${this.modelName}`,
      };
    } catch (err) {
      const isAbort = err && err.name === "AbortError";
      return {
        ok: false,
        models: [],
        message: isAbort
          ? `Timed out reaching ${this.baseUrl}. Is Ollama running?`
          : `Blocked or unreachable (${err?.message || err}). Start Ollama with: OLLAMA_ORIGINS="*" ollama serve`,
      };
    } finally {
      clearTimeout(timer);
    }
  }

  /** Fast synchronous lookup for cached tactical states (0.05ms, prevents unnecessary async ticks). */
  getCached(request) {
    const key = request.cacheKey || `${request.mode}:${request.state}`;
    if (!this._cache.has(key)) return null;
    const hit = this._cache.get(key);
    // Refresh LRU order
    this._cache.delete(key);
    this._cache.set(key, hit);
    this.cacheHits += 1;

    const hazardBox = request.detectedBoxes?.primary_hazard
      ? { type: "box", label: "primary_hazard", box: request.detectedBoxes.primary_hazard }
      : null;

    return {
      ...hit,
      hazard_box: hazardBox,
      latencyMs: 0.05,
      cached: true,
      cacheKey: key,
    };
  }

  async decideAsync(request) {
    const cached = this.getCached(request);
    if (cached) return cached;

    const key = request.cacheKey || `${request.mode}:${request.state}`;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
    const t0 = performance.now();

    try {
      const payload = {
        model: this.modelName,
        state: request.state,
        questions: request.questions,
      };
      const resp = await fetch(`${this.baseUrl}/v1/systemone`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
      if (!resp.ok) {
        const errText = await resp.text().catch(() => "");
        throw new Error(`HTTP ${resp.status}: ${errText.slice(0, 120)}`);
      }
      const data = await resp.json();
      const latencyMs = performance.now() - t0;
      const answers = data.answers || {};
      const usage = data.usage || {};

      // Choice
      const actRaw = answers.action || {};
      const actProbs = {};
      for (const act of ACTION_CHOICES) {
        actProbs[act] = Number(actRaw.probabilities?.[act] ?? 0.0);
      }
      const actChoice = String(actRaw.choice || actRaw.answer || "RUN_RIGHT");
      const actConf = Number(actRaw.confidence ?? actProbs[actChoice] ?? 0.0);

      // Noul
      const noulRaw = answers.must_jump || {};
      const noulVal = Number(noulRaw.noul ?? noulRaw.probability ?? 0.0);

      // Score
      const scoreRaw = answers.danger_level || {};
      const scoreVal = Number(scoreRaw.score ?? 0.0);
      const scoreLegend =
        scoreRaw.legend || Object.fromEntries(DANGER_LEVELS.map((lbl, i) => [String(i), lbl]));
      const scoreProbs = {};
      let scoreConf = 0.0;
      for (const [k, v] of Object.entries(scoreRaw.probabilities || {})) {
        const num = Number(v);
        scoreProbs[String(k)] = num;
        if (num > scoreConf) scoreConf = num;
      }
      if (scoreRaw.confidence !== undefined) scoreConf = Number(scoreRaw.confidence);

      const hazardBox = request.detectedBoxes?.primary_hazard
        ? { type: "box", label: "primary_hazard", box: request.detectedBoxes.primary_hazard }
        : null;

      const parsed = {
        backend: this.name,
        model: String(data.model || this.modelName),
        action: {
          type: "choice",
          choice: actChoice,
          probabilities: actProbs,
          confidence: actConf,
        },
        must_jump: {
          type: "noul",
          noul: noulVal,
        },
        danger_level: {
          type: "score",
          score: scoreVal,
          legend: scoreLegend,
          probabilities: scoreProbs,
          confidence: scoreConf,
        },
        hazard_box: hazardBox,
        latencyMs,
        inputTokens: Number(usage.input_tokens || 0),
        cached: false,
        cacheKey: key,
      };

      this.liveCalls += 1;
      this._cache.set(key, parsed);
      while (this._cache.size > this.cacheSize) {
        const oldestKey = this._cache.keys().next().value;
        this._cache.delete(oldestKey);
      }
      return parsed;
    } finally {
      clearTimeout(timer);
    }
  }
}
