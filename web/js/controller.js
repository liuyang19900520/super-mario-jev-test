// Autonomous 60Hz Level 1 Mario controller matching src/super_mario_jev/agent/controller.py

import { DANGER_SHORT_LABELS, buildSystemOneRequest } from "./jev/schema.js";
import { extractStructuredPerception } from "./perception/structured.js";
import { VisionPerception } from "./perception/vision.js";

export class JevMarioController {
  constructor({
    backend,
    mode = "vision",
    decisionIntervalFrames = 3,
    fallbackBackend = null,
  }) {
    this.backend = backend;
    this.fallbackBackend = fallbackBackend;
    this.mode = mode; // "vision" | "structured"
    this.decisionIntervalFrames = decisionIntervalFrames;
    this.vision = new VisionPerception();

    this.totalCalls = 0;
    this.cacheHits = 0;
    this.latenciesMs = [];
    this.lastResponse = null;
    this.lastRequest = null;
    this.lastSnapshot = null;
    this.lastError = "";

    this._jumpHoldFrames = 0;
    this._backoffFrames = 0;
    this._stuckFrames = 0;
    this._lastPlayerX = 0.0;
    this._frameCounter = 0;
    this._ollamaInFlight = false;
  }

  reset() {
    this.vision.reset();
    this._jumpHoldFrames = 0;
    this._backoffFrames = 0;
    this._stuckFrames = 0;
    this._lastPlayerX = 0.0;
    this._frameCounter = 0;
    this.lastResponse = null;
    this.lastRequest = null;
    this.lastSnapshot = null;
    this.lastError = "";
    this.totalCalls = 0;
    this.cacheHits = 0;
    this.latenciesMs = [];
  }

  setBackend(backend) {
    this.backend = backend;
    this.lastError = "";
    this.lastResponse = null;
  }

  setMode(mode) {
    this.mode = mode === "vision" ? "vision" : "structured";
    this.vision.reset();
  }

  toggleMode() {
    this.setMode(this.mode === "vision" ? "structured" : "vision");
    return this.mode;
  }

  _recordResponse(resp) {
    this.lastResponse = resp;
    this.totalCalls += 1;
    if (resp.cached) this.cacheHits += 1;
    this.latenciesMs.push(resp.latencyMs);
    if (this.latenciesMs.length > 200) this.latenciesMs.shift();
    this.lastError = "";
  }

  /** Computes perception (Structured or Pure-RGB ImageData), queries active Jev backend, returns ActionInput. */
  decideAction(engine, imageData = null) {
    this._frameCounter += 1;
    const p = engine.player;

    if (Math.abs(p.x - this._lastPlayerX) < 0.35 && p.onGround) {
      this._stuckFrames += 1;
    } else {
      this._stuckFrames = 0;
    }
    this._lastPlayerX = p.x;

    // 1. Perception snapshot
    const snapshot =
      this.mode === "vision" && imageData !== null
        ? this.vision.analyzeImageData(imageData)
        : extractStructuredPerception(engine, this._stuckFrames);
    this.lastSnapshot = snapshot;

    // 2. Query System One backend
    const shouldQuery =
      this.lastResponse === null ||
      this._frameCounter % Math.max(1, this.decisionIntervalFrames) === 0 ||
      snapshot.cacheKey !== this.lastResponse.cacheKey;

    if (shouldQuery) {
      const req = buildSystemOneRequest(snapshot);
      this.lastRequest = req;

      if (this.backend.name === "ollama") {
        const cached = this.backend.getCached(req);
        if (cached) {
          this._recordResponse(cached);
        } else if (!this._ollamaInFlight) {
          this._ollamaInFlight = true;
          const activeOllama = this.backend;
          activeOllama
            .decideAsync(req)
            .then((resp) => {
              if (this.backend === activeOllama) {
                this._recordResponse(resp);
              }
            })
            .catch((err) => {
              if (this.backend === activeOllama) {
                this.lastError = `Ollama unreachable (${err?.message || err}) — check OLLAMA_ORIGINS="*"`;
              }
            })
            .finally(() => {
              this._ollamaInFlight = false;
            });
        }
        // While awaiting first Ollama response or on error, keep safe local fallback telemetry if no response yet
        if (this.lastResponse === null && this.fallbackBackend) {
          const fb = this.fallbackBackend.decide(req);
          fb.model = `${activeOllamaName(this.backend)} (warming up...)`;
          this.lastResponse = fb;
        }
      } else {
        const resp = this.backend.decide(req);
        this._recordResponse(resp);
      }
    }

    const resp = this.lastResponse;
    if (!resp) {
      return { left: false, right: true, jump: false, run: true };
    }
    return this._translateResponseToInput(engine, resp);
  }

  _translateResponseToInput(engine, resp) {
    const p = engine.player;
    const choice = resp.action.choice;
    const mustJump = resp.must_jump.noul;
    const danger = resp.danger_level.score;

    if (this._backoffFrames > 0) {
      this._backoffFrames -= 1;
      return { left: true, right: false, jump: false, run: false };
    }

    if (choice === "BACK_OFF" && p.onGround) {
      this._backoffFrames = 14;
      this._jumpHoldFrames = 0;
      return { left: true, right: false, jump: false, run: false };
    }

    const wantHigh = choice === "JUMP_HIGH" || (mustJump >= 0.78 && danger >= 2.1);
    const wantShort = choice === "JUMP_SHORT" || (mustJump >= 0.58 && !wantHigh);

    if (p.onGround && (wantHigh || wantShort)) {
      const lowCeil = Boolean(this.lastSnapshot && this.lastSnapshot.features[11] > 0.5);
      this._jumpHoldFrames = wantHigh ? 26 : lowCeil ? 5 : 9;
      return { left: false, right: true, jump: true, run: true };
    }

    if (!p.onGround) {
      if (this._jumpHoldFrames > 0 && p.vy < 0.0) {
        this._jumpHoldFrames -= 1;
        return { left: false, right: true, jump: true, run: true };
      }
      if (choice === "JUMP_HIGH" && p.vy < -60.0) {
        return { left: false, right: true, jump: true, run: true };
      }
      this._jumpHoldFrames = 0;
      if (choice === "WAIT_HOLD") {
        return { left: p.vx > 110.0, right: p.vx < 40.0, jump: false, run: false };
      }
      if (choice === "BACK_OFF") {
        return { left: true, right: false, jump: false, run: false };
      }
      return { left: false, right: true, jump: false, run: true };
    }

    this._jumpHoldFrames = 0;
    if (choice === "WAIT_HOLD") {
      return { left: false, right: true, jump: false, run: false };
    }
    return { left: false, right: true, jump: false, run: true };
  }

  get avgLatencyMs() {
    if (this.latenciesMs.length === 0) return 0.0;
    let sum = 0.0;
    for (const v of this.latenciesMs) sum += v;
    return sum / this.latenciesMs.length;
  }

  getDangerLabel(score) {
    const idx = Math.max(0, Math.min(3, Math.round(score)));
    return DANGER_SHORT_LABELS[idx];
  }

  /** Builds a live Jev `/v1/systemone` JSON payload object for the Inspector panel. */
  buildInspectorPacket() {
    const snap = this.lastSnapshot;
    const resp = this.lastResponse;
    if (!snap || !resp) return null;

    const roundedProbs = {};
    for (const [k, v] of Object.entries(resp.action.probabilities || {})) {
      roundedProbs[k] = Number(v.toFixed(4));
    }

    return {
      endpoint: resp.backend === "ollama" ? `${this.backend.baseUrl}/v1/systemone` : `local://${resp.backend}/v1/systemone`,
      model: resp.model,
      mode: snap.mode,
      latency_ms: Number(resp.latencyMs.toFixed(3)),
      cached: Boolean(resp.cached),
      state: snap.stateText,
      cache_key: snap.cacheKey,
      answers: {
        action: {
          type: "choice",
          choice: resp.action.choice,
          confidence: Number(resp.action.confidence.toFixed(4)),
          probabilities: roundedProbs,
        },
        must_jump: {
          type: "noul",
          noul: Number(resp.must_jump.noul.toFixed(4)),
        },
        danger_level: {
          type: "score",
          score: Number(resp.danger_level.score.toFixed(3)),
          label: this.getDangerLabel(resp.danger_level.score),
        },
        ...(resp.hazard_box
          ? {
              hazard_box: {
                type: "box",
                label: resp.hazard_box.label,
                box: resp.hazard_box.box.toDict(),
              },
            }
          : {}),
      },
    };
  }
}

function activeOllamaName(backend) {
  return backend?.modelName || "tev1:0.8b";
}
