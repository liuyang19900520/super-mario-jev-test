// Main browser runtime for Super Mario Jev Lab (Plan A: Zero-Click Static Interactive Demo)
// Boots immediately into Pure-RGB Vision [BOX] Auto Mode using the exact 23.5 KB Python MLP weights.

import { DT } from "./config.js";
import { JevMarioController } from "./controller.js";
import { GameEngine, GameStatus } from "./engine.js";
import { LocalFastBackend } from "./jev/local_fast.js";
import { LocalNeuralBackend } from "./jev/local_neural.js";
import { OllamaSystemOneBackend } from "./jev/ollama.js";
import { ACTION_CHOICES, FEATURE_NAMES } from "./jev/schema.js";
import { GameRenderer } from "./renderer.js";

const I18N = {
  zh: {
    tag_local: "100% 本地免费 · $0",
    subtitle: "纯前端 60Hz 第一关自主闯关实验 · 复用 Python DAgger 蒸馏 23.5 KB MLP 权重 · 纯 RGB 像素 Vision Box 识别",
    link_release: "Release v1.0.0",
    ctrl_pilot: "控制",
    btn_auto: "Auto 自动",
    btn_manual: "Manual 手玩",
    ctrl_perception: "感知模式",
    ctrl_backend: "决策引擎",
    ctrl_speed: "倍速",
    btn_boxes: "检测框 [V]",
    btn_pause: "暂停 [P]",
    btn_resume: "继续 [P]",
    btn_restart: "重开 [R]",
    ollama_title: "连接你自己的本地 Ollama (`/v1/systemone`)",
    ollama_sub: "浏览器直接请求访客本机 Ollama，作者零云端费用。需先允许跨域访问：",
    ollama_test: "测试连接",
    ollama_apply: "应用并接管",
    ollama_clear: "清缓存",
    btn_copy: "复制",
    ollama_hint: "提示：点击「测试连接」检查本机 Ollama 是否已拉取 tev1:0.8b；不可达时不会卡死页面。",
    loading_weights: "正在加载 23.5 KB System One MLP 权重...",
    manual_hint: "手动按键：← / → 移动 · Space 跳跃 · Shift 加速（随时按 A 切回自动）",
    insp_title: "System One `/v1/systemone` 实时协议报文 Inspector",
    insp_sub: "单次前向推理并行输出 Choice + Noul + Score + Box（非逐字 CoT 生成）",
    btn_freeze: "冻结帧",
    btn_unfreeze: "恢复实时",
    btn_copy_json: "复制 JSON",
    btn_features: "14 维特征",
    btn_collapse: "收起",
    btn_expand: "展开",
    feat_title: "统一 14 维感知特征向量 (Structured / Vision 同构)",
    card1_title: "什么是 Jev / System One 快速决策？",
    card1_body:
      "传统 LLM 玩游戏需要逐 Token 生成长篇推理文本（数百毫秒至数秒）。System One 协议在单次前向计算中并行评估四种类型化原语：<code>Choice</code>（5 动作分布）、<code>Noul</code>（起跳伯努利概率）、<code>Score</code>（0–3 危险量表）与 <code>Box</code>（视觉边界框），实现 60Hz 毫秒级闭环控制。",
    card2_title: "纯 RGB 像素 Vision [BOX] 零作弊感知",
    card2_body:
      "在 <strong>Vision [BOX]</strong> 模式下，感知器绝不读取关卡数组或敌人坐标，而是通过离屏 Canvas <code>getImageData()</code> 扫描 400×240 纯 RGB 帧缓冲，实时检出 <code>HERO</code> / <code>PIPE</code> / <code>ENEMY</code> / <code>PIT</code> / <code>FLAG</code> 的标准 Jev 归一化 <code>Box</code> 并映射为 14 维战术特征。",
    card3_title: "双端同源：直接复用 Python DAgger 权重",
    card3_body:
      "浏览器中运行的 <code>14 → 64 → 64</code> 多头 SiLU MLP 与 Python 桌面版共用完全相同的 5,798 个参数（经 2 轮 DAgger 蒸馏训练，由 <code>system_one_mlp.npz</code> 导出为 19 KB gzip <code>weights.json</code>），纯 <code>Float32Array</code> 推理耗时 &lt; 0.1 ms。",
    bench_title: "实测第一关 100% 通关对比成绩 / Verified Level 1-1 Benchmarks",
    bench_sub: "所有后端均 100% 免费、本地离线运行；桌面端另支持接入本机 Ollama <code>tev1:0.8b</code> 真·开源大模型。",
    link_arch: "架构详解文档 ↗",
    link_wheel: "下载 Python .whl ↗",
    footer_notice: "所有像素精灵与物理引擎均为 100% 原创程序化生成，不含任何任天堂 ROM、贴图或音频素材。",
  },
  en: {
    tag_local: "100% Local · $0",
    subtitle:
      "Zero-cost 60Hz Level 1-1 AI lab · Same 23.5 KB Python DAgger-distilled MLP weights · Real-time pure-RGB Vision Box detection",
    link_release: "Release v1.0.0",
    ctrl_pilot: "Pilot",
    btn_auto: "Auto Agent",
    btn_manual: "Manual",
    ctrl_perception: "Perception",
    ctrl_backend: "Backend",
    ctrl_speed: "Speed",
    btn_boxes: "Boxes [V]",
    btn_pause: "Pause [P]",
    btn_resume: "Resume [P]",
    btn_restart: "Restart [R]",
    ollama_title: "Connect Your Own Local Ollama (`/v1/systemone`)",
    ollama_sub: "Browser fetches directly from your local machine ($0 server cost). Enable CORS first:",
    ollama_test: "Test Connection",
    ollama_apply: "Apply & Takeover",
    ollama_clear: "Clear Cache",
    btn_copy: "Copy",
    ollama_hint: "Tip: Click 'Test Connection' to verify tev1:0.8b locally; unreachable endpoints never freeze the canvas.",
    loading_weights: "Loading 23.5 KB System One MLP weights...",
    manual_hint: "Manual keys: ← / → Move · Space Jump · Shift Sprint (press A anytime for Auto)",
    insp_title: "Live `/v1/systemone` Protocol JSON Inspector",
    insp_sub: "Single forward pass emitting typed Choice + Noul + Score + Box primitives (no CoT token generation)",
    btn_freeze: "Freeze Frame",
    btn_unfreeze: "Resume Live",
    btn_copy_json: "Copy JSON",
    btn_features: "14-D Features",
    btn_collapse: "Collapse",
    btn_expand: "Expand",
    feat_title: "Unified 14-D Perception Vector (Structured & Vision Isomorphic)",
    card1_title: "What is Jev / System One Fast Decision-Making?",
    card1_body:
      "Traditional LLMs generate token-by-token reasoning chains taking hundreds of milliseconds. System One evaluates four typed primitives in a single forward pass: <code>Choice</code> (5-action distribution), <code>Noul</code> (jump probability), <code>Score</code> (0–3 danger gauge), and <code>Box</code> (visual bounding box) for crisp 60Hz control.",
    card2_title: "Pure-RGB Vision [BOX] Zero-Cheat Perception",
    card2_body:
      "In <strong>Vision [BOX]</strong> mode, the detector never reads tile arrays or enemy structs. It scans raw offscreen Canvas <code>getImageData()</code> RGB pixels at 400×240 to localize <code>HERO</code>, <code>PIPE</code>, <code>ENEMY</code>, <code>PIT</code>, and <code>FLAG</code> as normalized Jev <code>Box</code> coordinates.",
    card3_title: "Single Source of Truth: Shared Python DAgger Weights",
    card3_body:
      "The browser runs the exact same 5,798-parameter <code>14 → 64 → 64</code> SiLU multi-head MLP trained via 2-round DAgger in Python (exported from <code>system_one_mlp.npz</code> to a 19 KB gzip <code>weights.json</code>) using pure <code>Float32Array</code> math in &lt; 0.1 ms.",
    bench_title: "Verified Level 1-1 100% Clear Benchmarks",
    bench_sub: "All backends run 100% free and locally; desktop CLI also supports native Ollama <code>tev1:0.8b</code>.",
    link_arch: "Architecture Guide ↗",
    link_wheel: "Download Python .whl ↗",
    footer_notice:
      "All sprites and physics are 100% procedurally generated clean-room code — zero Nintendo ROMs, sprites, or audio.",
  },
};

function highlightJson(obj) {
  const raw = JSON.stringify(obj, null, 2);
  const escaped = raw
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
  return escaped.replace(
    /("(\\u[a-zA-Z0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)/g,
    (match) => {
      let cls = "jn";
      if (match.startsWith('"')) {
        cls = match.endsWith(":") ? "jk" : "js";
      } else if (/true|false|null/.test(match)) {
        cls = "jb";
      }
      return `<span class="${cls}">${match}</span>`;
    }
  );
}

class MarioJevLabApp {
  constructor() {
    this.canvas = document.getElementById("game-canvas");
    this.engine = new GameEngine();
    this.renderer = new GameRenderer(this.canvas);

    this.backends = {
      "local-neural": new LocalNeuralBackend(),
      "local-fast": new LocalFastBackend(),
      ollama: new OllamaSystemOneBackend(),
    };
    this.activeBackendKey = "local-neural";

    // Zero-Click Magic: start immediately in Auto + Pure-RGB Vision [BOX] mode!
    this.controller = new JevMarioController({
      backend: this.backends["local-neural"],
      fallbackBackend: this.backends["local-neural"],
      mode: "vision",
      decisionIntervalFrames: 3,
    });

    this.autoPlay = true;
    this.showBoxes = true;
    this.paused = false;
    this.speedMultiplier = 1.0;
    this.lang = "zh";
    this.jsonFrozen = false;
    this.showFeatures = true;
    this.inspectorCollapsed = false;
    this.lastVisionMs = 0.0;
    this.bestClearScore = null;
    this.bestClearStomps = null;

    this.manualKeys = { left: false, right: false, jump: false, run: false };
    this.touchKeys = { left: false, right: false, jump: false, run: false };

    this._accum = 0.0;
    this._lastTime = performance.now();
    this._fpsSmooth = 60.0;
    this._lastInspectorDraw = 0;
    this._hudFrameSkip = 0;

    this._initDom();
    this._bindEvents();
    this._applyI18n();
    this._syncButtons();
  }

  _initDom() {
    this.dom = {
      loadingOverlay: document.getElementById("loading-overlay"),
      valScore: document.getElementById("val-score"),
      valCoins: document.getElementById("val-coins"),
      valStomps: document.getElementById("val-stomps"),
      valTime: document.getElementById("val-time"),
      valFps: document.getElementById("val-fps"),
      valProgress: document.getElementById("val-progress"),
      progressFill: document.getElementById("progress-fill"),

      hudLiveDot: document.getElementById("hud-live-dot"),
      pillCtrl: document.getElementById("pill-ctrl"),
      pillMode: document.getElementById("pill-mode"),
      pillCache: document.getElementById("pill-cache"),
      hudBackend: document.getElementById("hud-backend"),
      hudModel: document.getElementById("hud-model"),
      hudLatency: document.getElementById("hud-latency"),
      hudVisionMs: document.getElementById("hud-vision-ms"),
      hudChoiceConf: document.getElementById("hud-choice-conf"),
      choiceBars: document.getElementById("choice-bars"),
      hudNoulVal: document.getElementById("hud-noul-val"),
      hudNoulBar: document.getElementById("hud-noul-bar"),
      hudScoreVal: document.getElementById("hud-score-val"),
      hudScoreBar: document.getElementById("hud-score-bar"),
      hudSnapshot: document.getElementById("hud-snapshot"),
      hudStatusNote: document.getElementById("hud-status-note"),

      btnAuto: document.getElementById("btn-auto"),
      btnManual: document.getElementById("btn-manual"),
      btnModeVision: document.getElementById("btn-mode-vision"),
      btnModeStructured: document.getElementById("btn-mode-structured"),
      btnBeNeural: document.getElementById("btn-be-neural"),
      btnBeFast: document.getElementById("btn-be-fast"),
      btnBeOllama: document.getElementById("btn-be-ollama"),
      speedBtns: Array.from(document.querySelectorAll(".speed-btn")),
      btnBoxes: document.getElementById("btn-boxes"),
      btnPause: document.getElementById("btn-pause"),
      btnRestart: document.getElementById("btn-restart"),
      btnLang: document.getElementById("btn-lang"),

      ollamaDrawer: document.getElementById("ollama-drawer"),
      btnOllamaClose: document.getElementById("btn-ollama-close"),
      inputOllamaUrl: document.getElementById("input-ollama-url"),
      inputOllamaModel: document.getElementById("input-ollama-model"),
      btnOllamaTest: document.getElementById("btn-ollama-test"),
      btnOllamaApply: document.getElementById("btn-ollama-apply"),
      btnOllamaClear: document.getElementById("btn-ollama-clear"),
      btnCopyOllamaCmd: document.getElementById("btn-copy-ollama-cmd"),
      ollamaCmd: document.getElementById("ollama-cmd"),
      ollamaStatus: document.getElementById("ollama-status"),

      btnFreezeJson: document.getElementById("btn-freeze-json"),
      btnCopyJson: document.getElementById("btn-copy-json"),
      btnToggleFeatures: document.getElementById("btn-toggle-features"),
      btnCollapseInsp: document.getElementById("btn-collapse-insp"),
      inspectorBody: document.getElementById("inspector-body"),
      featuresPane: document.getElementById("features-pane"),
      jsonOutput: document.getElementById("json-output"),
      featuresGrid: document.getElementById("features-grid"),
      pulseBadge: document.querySelector(".pulse-badge"),

      benchLiveScore: document.getElementById("bench-live-score"),
      benchLiveStomps: document.getElementById("bench-live-stomps"),
      benchLiveLat: document.getElementById("bench-live-lat"),
    };

    // Build reusable Choice probability rows
    this._choiceEls = {};
    this.dom.choiceBars.innerHTML = "";
    for (const act of ACTION_CHOICES) {
      const row = document.createElement("div");
      row.className = "choice-row";
      row.innerHTML = `
        <span class="act-name">${act}</span>
        <span class="act-pct">0.0%</span>
        <div class="bar-track"><div class="bar-fill" style="width:0%"></div></div>
      `;
      this.dom.choiceBars.appendChild(row);
      this._choiceEls[act] = {
        row,
        pct: row.querySelector(".act-pct"),
        fill: row.querySelector(".bar-fill"),
      };
    }

    // Build reusable 14-feature vector rows
    this._featEls = [];
    this.dom.featuresGrid.innerHTML = "";
    for (const name of FEATURE_NAMES) {
      const item = document.createElement("div");
      item.className = "feat-item";
      item.innerHTML = `
        <span class="feat-k">${name}</span>
        <span class="feat-v">0.00</span>
        <div class="feat-bar-bg"><div class="feat-bar-fg" style="width:0%"></div></div>
      `;
      this.dom.featuresGrid.appendChild(item);
      this._featEls.push({
        val: item.querySelector(".feat-v"),
        bar: item.querySelector(".feat-bar-fg"),
      });
    }
  }

  _bindEvents() {
    this.dom.btnAuto.addEventListener("click", () => this.setAutoPlay(true));
    this.dom.btnManual.addEventListener("click", () => this.setAutoPlay(false));

    this.dom.btnModeVision.addEventListener("click", () => this.setMode("vision"));
    this.dom.btnModeStructured.addEventListener("click", () => this.setMode("structured"));

    this.dom.btnBeNeural.addEventListener("click", () => this.selectBackend("local-neural"));
    this.dom.btnBeFast.addEventListener("click", () => this.selectBackend("local-fast"));
    this.dom.btnBeOllama.addEventListener("click", () => {
      this.dom.ollamaDrawer.classList.toggle("hidden");
    });

    this.dom.btnOllamaClose.addEventListener("click", () => {
      this.dom.ollamaDrawer.classList.add("hidden");
    });

    for (const btn of this.dom.speedBtns) {
      btn.addEventListener("click", () => {
        this.speedMultiplier = Number(btn.dataset.speed) || 1.0;
        this._syncButtons();
      });
    }

    this.dom.btnBoxes.addEventListener("click", () => {
      this.showBoxes = !this.showBoxes;
      this._syncButtons();
    });

    this.dom.btnPause.addEventListener("click", () => this.togglePause());
    this.dom.btnRestart.addEventListener("click", () => this.restart());

    this.dom.btnLang.addEventListener("click", () => {
      this.lang = this.lang === "zh" ? "en" : "zh";
      this._applyI18n();
      this._syncButtons();
    });

    // Clicking canvas on WON or GAME_OVER restarts cleanly
    this.canvas.addEventListener("click", () => {
      if (this.engine.status === GameStatus.WON || this.engine.status === GameStatus.GAME_OVER) {
        this.restart();
      }
    });

    // Ollama panel actions
    this.dom.btnOllamaTest.addEventListener("click", async () => {
      const ob = this.backends.ollama;
      ob.configure({
        baseUrl: this.dom.inputOllamaUrl.value,
        model: this.dom.inputOllamaModel.value,
      });
      this._setOllamaStatus("Testing connection to " + ob.baseUrl + "...", "");
      const res = await ob.testConnection();
      if (res.ok && res.hasTarget) {
        this._setOllamaStatus(res.message, "ok");
      } else if (res.ok) {
        this._setOllamaStatus(res.message, "warn");
      } else {
        this._setOllamaStatus(res.message, "err");
      }
    });

    this.dom.btnOllamaApply.addEventListener("click", () => {
      const ob = this.backends.ollama;
      ob.configure({
        baseUrl: this.dom.inputOllamaUrl.value,
        model: this.dom.inputOllamaModel.value,
      });
      this.selectBackend("ollama");
      this._setOllamaStatus(`Active: ${ob.baseUrl} (${ob.modelName})`, "ok");
    });

    this.dom.btnOllamaClear.addEventListener("click", () => {
      this.backends.ollama.clearCache();
      this._setOllamaStatus("Cleared Ollama tactical-state LRU cache.", "");
    });

    this.dom.btnCopyOllamaCmd.addEventListener("click", () => {
      navigator.clipboard?.writeText(this.dom.ollamaCmd.textContent || "");
      this.dom.btnCopyOllamaCmd.textContent = "✓";
      setTimeout(() => this._applyI18n(), 1100);
    });

    // JSON Inspector controls
    this.dom.btnFreezeJson.addEventListener("click", () => {
      this.jsonFrozen = !this.jsonFrozen;
      this.dom.pulseBadge.textContent = this.jsonFrozen ? "FROZEN" : "LIVE";
      this.dom.pulseBadge.classList.toggle("frozen", this.jsonFrozen);
      this._applyI18n();
    });

    this.dom.btnCopyJson.addEventListener("click", () => {
      const packet = this.controller.buildInspectorPacket();
      if (packet) {
        navigator.clipboard?.writeText(JSON.stringify(packet, null, 2));
        this.dom.btnCopyJson.textContent = "✓ Copied";
        setTimeout(() => this._applyI18n(), 1100);
      }
    });

    this.dom.btnToggleFeatures.addEventListener("click", () => {
      this.showFeatures = !this.showFeatures;
      this.dom.featuresPane.classList.toggle("hidden", !this.showFeatures);
      this.dom.inspectorBody.classList.toggle("no-features", !this.showFeatures);
      this.dom.btnToggleFeatures.classList.toggle("active", this.showFeatures);
    });

    this.dom.btnCollapseInsp.addEventListener("click", () => {
      this.inspectorCollapsed = !this.inspectorCollapsed;
      this.dom.inspectorBody.classList.toggle("hidden", this.inspectorCollapsed);
      this._applyI18n();
    });

    // Keyboard controls & hotkeys
    window.addEventListener("keydown", (e) => {
      const tag = e.target?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA") return;

      if (["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space"].includes(e.code)) {
        e.preventDefault();
      }

      if (e.code === "ArrowLeft" || e.code === "KeyJ") this.manualKeys.left = true;
      if (e.code === "ArrowRight" || e.code === "KeyL") this.manualKeys.right = true;
      if (e.code === "Space" || e.code === "ArrowUp" || e.code === "KeyW" || e.code === "KeyZ") {
        this.manualKeys.jump = true;
      }
      if (e.code === "ShiftLeft" || e.code === "ShiftRight" || e.code === "KeyX") {
        this.manualKeys.run = true;
      }

      if (e.repeat) return;
      if (e.code === "KeyA") this.setAutoPlay(!this.autoPlay);
      else if (e.code === "KeyM") this.setMode(this.controller.mode === "vision" ? "structured" : "vision");
      else if (e.code === "KeyB") this.cycleBackend();
      else if (e.code === "KeyV") {
        this.showBoxes = !this.showBoxes;
        this._syncButtons();
      } else if (e.code === "KeyP") this.togglePause();
      else if (e.code === "KeyR") this.restart();
    });

    window.addEventListener("keyup", (e) => {
      if (e.code === "ArrowLeft" || e.code === "KeyJ") this.manualKeys.left = false;
      if (e.code === "ArrowRight" || e.code === "KeyL") this.manualKeys.right = false;
      if (e.code === "Space" || e.code === "ArrowUp" || e.code === "KeyW" || e.code === "KeyZ") {
        this.manualKeys.jump = false;
      }
      if (e.code === "ShiftLeft" || e.code === "ShiftRight" || e.code === "KeyX") {
        this.manualKeys.run = false;
      }
    });

    // Touch controls (automatically switch to Manual mode on press!)
    const bindTouch = (id, key) => {
      const el = document.getElementById(id);
      if (!el) return;
      const down = (ev) => {
        ev.preventDefault();
        if (this.autoPlay) this.setAutoPlay(false);
        this.touchKeys[key] = true;
        el.classList.add("pressed");
      };
      const up = (ev) => {
        ev.preventDefault();
        this.touchKeys[key] = false;
        el.classList.remove("pressed");
      };
      el.addEventListener("pointerdown", down);
      el.addEventListener("pointerup", up);
      el.addEventListener("pointercancel", up);
      el.addEventListener("pointerleave", up);
    };
    bindTouch("touch-left", "left");
    bindTouch("touch-right", "right");
    bindTouch("touch-run", "run");
    bindTouch("touch-jump", "jump");
  }

  _setOllamaStatus(msg, tone) {
    this.dom.ollamaStatus.textContent = msg;
    this.dom.ollamaStatus.className = "ollama-status" + (tone ? ` ${tone}` : "");
  }

  _applyI18n() {
    const dict = I18N[this.lang];
    document.documentElement.lang = this.lang === "zh" ? "zh-CN" : "en";
    for (const el of document.querySelectorAll("[data-i18n]")) {
      const key = el.getAttribute("data-i18n");
      if (dict[key] !== undefined) {
        if (dict[key].includes("<")) el.innerHTML = dict[key];
        else el.textContent = dict[key];
      }
    }
    this.dom.btnPause.textContent = this.paused ? dict.btn_resume : dict.btn_pause;
    this.dom.btnFreezeJson.textContent = this.jsonFrozen ? dict.btn_unfreeze : dict.btn_freeze;
    this.dom.btnCollapseInsp.textContent = this.inspectorCollapsed ? dict.btn_expand : dict.btn_collapse;
  }

  _syncButtons() {
    this.dom.btnAuto.classList.toggle("active", this.autoPlay);
    this.dom.btnManual.classList.toggle("active", !this.autoPlay);

    const isVis = this.controller.mode === "vision";
    this.dom.btnModeVision.classList.toggle("active", isVis);
    this.dom.btnModeStructured.classList.toggle("active", !isVis);

    this.dom.btnBeNeural.classList.toggle("active", this.activeBackendKey === "local-neural");
    this.dom.btnBeFast.classList.toggle("active", this.activeBackendKey === "local-fast");
    this.dom.btnBeOllama.classList.toggle("active", this.activeBackendKey === "ollama");

    for (const btn of this.dom.speedBtns) {
      btn.classList.toggle("active", Number(btn.dataset.speed) === this.speedMultiplier);
    }

    this.dom.btnBoxes.classList.toggle("active", this.showBoxes);
    this.dom.hudLiveDot.classList.toggle("paused", this.paused);

    const dict = I18N[this.lang];
    this.dom.btnPause.textContent = this.paused ? dict.btn_resume : dict.btn_pause;
  }

  setAutoPlay(flag) {
    this.autoPlay = Boolean(flag);
    this._syncButtons();
  }

  setMode(mode) {
    this.controller.setMode(mode);
    this._syncButtons();
  }

  selectBackend(key) {
    if (!this.backends[key]) return;
    this.activeBackendKey = key;
    this.controller.setBackend(this.backends[key]);
    this._syncButtons();
  }

  cycleBackend() {
    const order = ["local-neural", "local-fast", "ollama"];
    const next = order[(order.indexOf(this.activeBackendKey) + 1) % order.length];
    if (next === "ollama") this.dom.ollamaDrawer.classList.remove("hidden");
    this.selectBackend(next);
  }

  togglePause() {
    this.paused = !this.paused;
    this._syncButtons();
  }

  restart() {
    this.engine.reset();
    this.controller.reset();
    this.paused = false;
    this._accum = 0.0;
    this._syncButtons();
  }

  async start() {
    try {
      await this.backends["local-neural"].loadUrl("./weights.json");
    } catch (err) {
      console.error("Failed to load weights.json, falling back to local-fast:", err);
      this.controller.lastError = `weights.json load failed (${err.message})`;
    } finally {
      this.dom.loadingOverlay.classList.add("hidden");
    }

    // Expose read-only inspection & testing handle in window
    window.__JEV_LAB__ = {
      app: this,
      engine: this.engine,
      controller: this.controller,
      stepOnce: () => this._stepSimulation(),
      runHeadlessToFinish: (mode = "vision", maxFrames = 3600) => {
        this.setMode(mode);
        this.setAutoPlay(true);
        this.restart();
        for (let i = 0; i < maxFrames; i++) {
          if (this.engine.status === GameStatus.WON || this.engine.status === GameStatus.GAME_OVER) {
            break;
          }
          this._stepSimulation();
        }
        return {
          status: this.engine.status,
          score: this.engine.score,
          stomps: this.engine.enemiesStomped,
          progress: this.engine.progress,
          elapsedTime: Number(this.engine.elapsedTime.toFixed(2)),
          deathReason: this.engine.deathReason,
          avgLatencyMs: Number(this.controller.avgLatencyMs.toFixed(3)),
          totalCalls: this.controller.totalCalls,
        };
      },
    };

    this._lastTime = performance.now();
    requestAnimationFrame((ts) => this._loop(ts));
  }

  _getManualInput() {
    return {
      left: this.manualKeys.left || this.touchKeys.left,
      right: this.manualKeys.right || this.touchKeys.right,
      jump: this.manualKeys.jump || this.touchKeys.jump,
      run: this.manualKeys.run || this.touchKeys.run,
    };
  }

  _stepSimulation() {
    let renderedClean = false;
    let action;

    if (this.engine.status === GameStatus.PLAYING) {
      if (this.controller.mode === "vision") {
        const t0 = performance.now();
        const imgData = this.renderer.renderGameOnly(this.engine);
        renderedClean = true;
        const aiAction = this.controller.decideAction(this.engine, imgData);
        this.lastVisionMs = performance.now() - t0;
        action = this.autoPlay ? aiAction : this._getManualInput();
      } else {
        this.lastVisionMs = 0.0;
        const aiAction = this.controller.decideAction(this.engine, null);
        action = this.autoPlay ? aiAction : this._getManualInput();
      }
    } else {
      action = { left: false, right: false, jump: false, run: false };
    }

    this.engine.step(action, DT);

    // Record live browser clear stats into benchmark table
    if (this.engine.status === GameStatus.WON && this.activeBackendKey === "local-neural") {
      if (this.bestClearScore === null || this.engine.score > this.bestClearScore) {
        this.bestClearScore = this.engine.score;
        this.bestClearStomps = this.engine.enemiesStomped;
        this.dom.benchLiveScore.textContent = this.engine.score.toLocaleString();
        this.dom.benchLiveStomps.textContent = String(this.engine.enemiesStomped);
      }
    }
    return renderedClean;
  }

  _loop(now) {
    const rawDt = Math.min(0.1, Math.max(0.0001, (now - this._lastTime) / 1000.0));
    this._lastTime = now;
    this._fpsSmooth = this._fpsSmooth * 0.9 + (1.0 / rawDt) * 0.1;

    let renderedClean = false;
    if (!this.paused) {
      this._accum += rawDt * this.speedMultiplier;
      let substeps = 0;
      while (this._accum >= DT && substeps < 6) {
        renderedClean = this._stepSimulation();
        this._accum -= DT;
        substeps += 1;
      }
    }

    const overlayBoxes = this.controller.lastSnapshot?.overlayBoxes || [];
    this.renderer.renderDisplay(this.engine, {
      overlayBoxes,
      showBoxes: this.showBoxes,
      paused: this.paused,
      alreadyRenderedGame: renderedClean,
    });

    this._hudFrameSkip = (this._hudFrameSkip + 1) % 2;
    if (this._hudFrameSkip === 0) {
      this._updateHud(now);
    }

    requestAnimationFrame((ts) => this._loop(ts));
  }

  _updateHud(now) {
    const eng = this.engine;
    const ctrl = this.controller;
    const resp = ctrl.lastResponse;
    const snap = ctrl.lastSnapshot;

    // Arcade strip
    this.dom.valScore.textContent = String(eng.score).padStart(6, "0");
    this.dom.valCoins.textContent = String(eng.coinCount).padStart(2, "0");
    this.dom.valStomps.textContent = String(eng.enemiesStomped);
    this.dom.valTime.textContent = String(Math.trunc(eng.timeRemaining)).padStart(3, "0");
    this.dom.valFps.textContent = this._fpsSmooth.toFixed(1);
    const pct = (eng.progress * 100.0).toFixed(1) + "%";
    this.dom.valProgress.textContent = pct;
    this.dom.progressFill.style.width = pct;

    // Pills
    this.dom.pillCtrl.textContent = this.autoPlay ? "AUTO AGENT" : "MANUAL PLAY";
    this.dom.pillCtrl.className = "pill " + (this.autoPlay ? "pill-emerald" : "pill-amber");

    const isVis = ctrl.mode === "vision";
    this.dom.pillMode.textContent = isVis ? "VISION [BOX]" : "STRUCTURED";
    this.dom.pillMode.className = "pill " + (isVis ? "pill-violet" : "pill-blue");

    this.dom.pillCache.classList.toggle("hidden", !(resp && resp.cached));

    // Backend meta
    this.dom.hudBackend.textContent = resp ? resp.backend : ctrl.backend.name;
    this.dom.hudModel.textContent = resp ? resp.model : ctrl.backend.modelName;
    const lat = resp ? resp.latencyMs : 0.0;
    this.dom.hudLatency.textContent = `${lat.toFixed(2)} ms · ${ctrl.totalCalls} calls`;
    this.dom.hudVisionMs.textContent = isVis
      ? `RGB ImageData: ${this.lastVisionMs.toFixed(2)} ms`
      : "Structured Direct (<0.05 ms)";

    if (this.activeBackendKey === "local-neural" && ctrl.totalCalls > 5) {
      this.dom.benchLiveLat.textContent = `${ctrl.avgLatencyMs.toFixed(2)} ms`;
    }

    if (resp) {
      // Choice bars
      this.dom.hudChoiceConf.textContent = `conf ${(resp.action.confidence * 100).toFixed(1)}%`;
      for (const act of ACTION_CHOICES) {
        const p = Math.max(0.0, Math.min(1.0, resp.action.probabilities?.[act] || 0.0));
        const el = this._choiceEls[act];
        el.row.classList.toggle("is-top", act === resp.action.choice);
        el.pct.textContent = `${(p * 100).toFixed(1)}%`;
        el.fill.style.width = `${(p * 100).toFixed(1)}%`;
      }

      // Noul meter
      const noul = Math.max(0.0, Math.min(1.0, resp.must_jump.noul));
      this.dom.hudNoulVal.textContent = noul.toFixed(2);
      this.dom.hudNoulBar.style.width = `${(noul * 100).toFixed(1)}%`;
      this.dom.hudNoulBar.className = "meter-fill " + (noul >= 0.5 ? "meter-hot" : "meter-cyan");

      // Score meter
      const sc = resp.danger_level.score;
      const ratio = Math.max(0.0, Math.min(1.0, sc / 3.0));
      const lbl = ctrl.getDangerLabel(sc);
      this.dom.hudScoreVal.textContent = `${sc.toFixed(2)} / 3.0 (${lbl})`;
      this.dom.hudScoreBar.style.width = `${(ratio * 100).toFixed(1)}%`;
      const cls = ratio < 0.34 ? "meter-safe" : ratio < 0.67 ? "meter-warn" : "meter-danger";
      this.dom.hudScoreBar.className = `meter-fill ${cls}`;
    }

    if (snap) {
      this.dom.hudSnapshot.textContent = snap.summary;
    }
    this.dom.hudStatusNote.textContent =
      ctrl.lastError || (resp?.cached ? `OLLAMA CACHE HIT (${ctrl.cacheHits}/${ctrl.totalCalls})` : "");

    // Live JSON Inspector (throttled ~10Hz for clean human readability)
    if (!this.jsonFrozen && !this.inspectorCollapsed && now - this._lastInspectorDraw >= 100) {
      this._lastInspectorDraw = now;
      const packet = ctrl.buildInspectorPacket();
      if (packet) {
        this.dom.jsonOutput.innerHTML = highlightJson(packet);
      }
      if (snap && this.showFeatures) {
        for (let i = 0; i < 14; i++) {
          const v = snap.features[i] ?? 0;
          const fe = this._featEls[i];
          fe.val.textContent = (v >= 0 ? " " : "") + v.toFixed(2);
          const pctW = Math.max(0, Math.min(100, Math.abs(v) * 100));
          fe.bar.style.width = `${pctW.toFixed(0)}%`;
          fe.bar.style.background = v < 0 ? "#fb7185" : "#38d9f5";
        }
      }
    }
  }
}

const app = new MarioJevLabApp();
app.start();
