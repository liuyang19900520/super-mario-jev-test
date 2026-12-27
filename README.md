# Super Mario Jev Test (`super-mario-jev-test`)

[![Live Web Demo](https://img.shields.io/badge/%E2%96%B6%20Live%20Web%20Demo-GitHub%20Pages-34d399?style=for-the-badge)](https://liuyang19900520.github.io/super-mario-jev-test/)
[![CI](https://github.com/liuyang19900520/super-mario-jev-test/actions/workflows/ci.yml/badge.svg)](https://github.com/liuyang19900520/super-mario-jev-test/actions/workflows/ci.yml)
[![Pages](https://github.com/liuyang19900520/super-mario-jev-test/actions/workflows/pages.yml/badge.svg)](https://github.com/liuyang19900520/super-mario-jev-test/actions/workflows/pages.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

> **在线即玩 / Try Live in Browser (Zero Install, \$0):** https://liuyang19900520.github.io/super-mario-jev-test/
> 打开即自动以 **纯 RGB 像素 Vision (`Box`)** 模式跑完第一关，直接复用 Python 训练的同一份 `23.5 KB` System One MLP 权重（`19 KB` gzip JSON），内置实时 `/v1/systemone` JSON Inspector 与访客本机 Ollama `tev1:0.8b` 彩蛋联动。

一个 **100% 免费、100% 纯本地运行、零版权风险** 的超级玛丽第一关（World 1-1 风格）自动闯关学习项目，采用 **Jev / System One 快速决策协议**（`Choice` / `Noul` / `Score` / `Box`），支持 **结构化状态** 与 **纯 RGB 画面像素视觉 (`Box`)** 双模式实时切换，并附带 Pygame 桌面可视化 HUD 与开箱即用的发布包。

> **Clean-Room Community Learning Project**: Built entirely with original procedural pixel sprites and clean-room physics (zero Nintendo ROMs, zero ripped sprite sheets, zero copyrighted audio). See [NOTICE.md](NOTICE.md).

---

## 实时自动通关演示 / Live Level 1-1 Clear Demo

![Pure-RGB Vision Box Mode Level 1 Clear Demo](assets/demo_level1_vision.gif)

| 纯 RGB 视觉模式 (`VISION [BOX]`) 跨越水管 | 通关结算 (`LEVEL 1-1 CLEAR!`) |
| :---: | :---: |
| ![Vision Pipes](assets/vision_pipes.png) | ![Vision Clear](assets/vision_clear.png) |

| 结构化状态模式 (`STRUCTURED`) | 中段连跳与敌人检测 |
| :---: | :---: |
| ![Structured Pipes](assets/structured_pipes.png) | ![Vision Mid](assets/vision_mid.png) |

---

## 核心特性 / Key Features

1. **100% 本地 & 免费执行（零第三方云端 API / 零费用）**
   - **`local-neural`（默认，零外部服务依赖）**：内置基于 DAgger 蒸馏训练的纯 NumPy 多头 System One 神经网络（`14 -> 64 -> 64 -> Choice/Noul/Score`，仅 **23.5 KB**，已打包进 Wheel），单次推理 **~0.1 ms**，下载即刻离线 60 FPS 通关第一关。
   - **`ollama`（真·本地开源 System One 大模型）**：原生对接 **Ollama v0.35+** 的 `/v1/systemone` 接口（与 TypeSafe AI Jev 协议兼容），本地免费运行 Together AI 开源决策模型 **`tev1:0.8b`**（或 `tev1` / `nimble`），内置战术状态缓存与窗口非阻塞异步推理线程。
   - **`local-fast`**：校准概率型 System One 参考基准引擎（同时作为 `scripts/train_local_jev.py` 的教师策略）。
2. **双模式感知（运行中按 `[M]` 一键热切换）**
   - **Structured 模式**：提取前方障碍物高度/距离、坑位宽度/距离、敌人相对位移与朝向、头顶低矮砖块、旗杆距离等语义特征。
   - **Vision (`Box`) 模式**：**完全不读取游戏内存坐标**，直接从 Pygame 渲染的 RGB 像素帧缓冲中做向量化色彩与连通域定位，输出标准 Jev `Box(top, bottom, left, right)` 归一化边界框，并在游戏画面实时绘制识别框（`HERO` / `PIPE` / `ENEMY` / `PIT` / `FLAG`）。
3. **无版权风险社区学习引擎（Pygame-CE）**
   - 全部精灵（人物、蘑菇怪、龟壳怪、水管、砖块、问号块、阶梯、旗杆、城堡、云朵山丘）均由 `sprites.py` 程序化像素生成。
   - 完整覆盖经典第一关核心节奏：开局问号块与变大蘑菇、4 根递增高度绿色水管、3 处经典深坑、浮空砖阵、双金字塔阶梯、终极冲刺旗杆与城堡动画。
4. **实时 Jev System One 决策仪表盘**
   - 右侧独立面板实时展示 5 动作 `Choice` 概率条、`Noul (must_jump)` 跳跃置信条、`Score (danger_level)` 危险度热力条、实时延迟与调用次数。

---

## 实测通关成绩 / Verified Level 1-1 Benchmarks

实测环境：macOS Intel Core i9-9980HK (CPU-only) · Python 3.12 · Pygame-CE 2.5.9 · Ollama 0.40.26：

| Backend | Model | Perception Mode | Level 1 Result | Score | Stomps | In-Game Time | Avg Latency | Cost |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`local-neural`** *(default)* | `system-one-mlp-64x64` (23.5 KB) | `structured` | **100.0% WON** | 2,724 | 2 | 22.15 s | **0.08 ms** | \$0 (Offline) |
| **`local-neural`** *(default)* | `system-one-mlp-64x64` (23.5 KB) | `vision` (Pure RGB `Box`) | **100.0% WON** | 2,292 | 2 | 22.72 s | **0.12 ms** | \$0 (Offline) |
| **`ollama`** *(local LLM)* | `tev1:0.8b` via `/v1/systemone` | `structured` | **100.0% WON** | **2,956** | **6** | 30.98 s | **92.54 ms** *(39 live + 777 cached)* | \$0 (Local) |
| **`local-fast`** *(baseline)* | `system-one-calibrated-v1` | `structured` | **100.0% WON** | 2,724 | 2 | 22.22 s | **0.02 ms** | \$0 (Offline) |
| **`local-fast`** *(baseline)* | `system-one-calibrated-v1` | `vision` (Pure RGB `Box`) | **100.0% WON** | 2,592 | 3 | 22.55 s | **0.03 ms** | \$0 (Offline) |

---

## 系统架构 / Architecture

```mermaid
flowchart LR
    Game["Clean-Room Pygame Level 1-1 (60Hz)"]
    Game -->|"Structured Mode"| Struct["Structured Perception\n(14 features + semantic state)"]
    Game -->|"Vision Mode (RGB Pixels Only)"| Vision["Pure-RGB Framebuffer Detector\n(Jev Box: HERO/PIPE/ENEMY/PIT/FLAG)"]
    Struct --> Req["Jev SystemOneRequest\nChoice + Noul + Score"]
    Vision --> Req
    Req --> B1["local-neural (Default)\nBundled NumPy MLP (0.1ms)"]
    Req --> B2["ollama (/v1/systemone)\nLocal tev1:0.8b (Free)"]
    Req --> B3["local-fast\nCalibrated Probabilistic Baseline"]
    B1 --> Ctrl["Action Controller + Live HUD"]
    B2 --> Ctrl
    B3 --> Ctrl
    Ctrl -->|"ActionInput (L/R/Jump/Run)"| Game
```

---

## 快速开始 / Quick Start

### 1. 安装（支持从源码或 GitHub Release Wheel 安装）

```bash
git clone https://github.com/liuyang19900520/super-mario-jev-test.git
cd super-mario-jev-test
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

也可以直接下载 [GitHub Releases](https://github.com/liuyang19900520/super-mario-jev-test/releases) 中的 `.whl` 包：

```bash
pip install super_mario_jev_test-1.0.0-py3-none-any.whl
```

### 2. 启动桌面窗口观看自动过关（零配置、完全免费离线）

```bash
# 默认：内置 local-neural MLP + 结构化模式
super-mario-jev

# 纯 RGB 视觉 Box 模式（画面实时画出 HERO / PIPE / ENEMY / PIT 识别框）
super-mario-jev --mode vision

# 人工手玩模式（随时按 A 切换自动接管）
super-mario-jev --manual
```

### 3. （可选）接入本地免费 Ollama `tev1:0.8b` 真实 `/v1/systemone` 模型

需要 **Ollama v0.35.0+**（完全免费、纯本地运行）：

```bash
# 安装 Ollama 后拉取 833MB 的开源 System One 模型
ollama pull tev1:0.8b

# 窗口模式运行（支持按 B 随时在 local-neural / local-fast / ollama 之间热切换）
super-mario-jev --backend ollama --ollama-model tev1:0.8b

# 无头同步评测模式（每类新战术状态都实时请求本地 /v1/systemone）
super-mario-jev --backend ollama --ollama-model tev1:0.8b --headless --sync
```

### 4. 窗口快捷键 / Interactive Hotkeys

| 按键 / Key | 功能 / Action |
| :---: | :--- |
| `A` | 切换 **自动托管 (AUTO)** / **人工手玩 (MANUAL)** |
| `M` | 切换 **结构化模式 (STRUCTURED)** / **纯 RGB 视觉模式 (VISION [BOX])** |
| `B` | 热切换本地模型引擎 (`local-neural` → `local-fast` → `ollama`) |
| `V` | 显示 / 隐藏画面上的 Jev `Box` 检测框 |
| `R` | 重开第一关 |
| `P` | 暂停 / 继续 |
| `←` `→` `Space` `Shift` | 人工操作（移动 / 跳跃 / 加速跑） |
| `ESC` | 退出 |

---

## 开发、训练与测试 / Development & Testing

```bash
# 运行全部单元测试与端到端第一关通关测试（Structured + Vision 双模式）
pytest -v

# 重新执行 DAgger 蒸馏训练并生成内置轻量权重 src/super_mario_jev/weights/system_one_mlp.npz
python scripts/train_local_jev.py

# 将训练好的 MLP 权重导出为浏览器静态实验版 JSON (web/weights.json, ~48 KB / 19 KB gzip)
python scripts/export_web_weights.py

# 本地预览静态 Web 实验版
python -m http.server 8765 --directory web

# 重新录制 README 演示截图与 GIF
python scripts/capture_demo.py

# 构建发布包（wheel + sdist）
python -m build
```

---

## 仓库历史说明 / Repository History

原 2018 年的 Spring Cloud 博客演示代码（`robotlife-blog-service`）已完整保留在归档分支 [`archive/robotlife-blog-service`](https://github.com/liuyang19900520/super-mario-jev-test/tree/archive/robotlife-blog-service)，当前 `main` 分支为全新重写的 `super-mario-jev-test`。

## License

Released under the [MIT License](LICENSE). See [NOTICE.md](NOTICE.md) for the clean-room educational copyright notice.
