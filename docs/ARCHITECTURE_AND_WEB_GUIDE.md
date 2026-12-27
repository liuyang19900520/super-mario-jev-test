# Super Mario Jev Test：全景架构详解与 Web 实验作品发布指南

> 适用版本：`v1.0.0` · 本地代码目录：`super-mario-jev-test`（共 4,562 行 Python 代码，零第三方云端依赖，零版权素材）

---

## 第一部分：项目整体结构与逐模块超详细拆解

### 1.1 目录结构全景

```text
super-mario-jev-test/
├── pyproject.toml                       # PEP 621 打包配置、`super-mario-jev` CLI 入口与内置权重打包规则
├── LICENSE / NOTICE.md / CHANGELOG.md   # MIT 协议、无版权风险 Clean-Room 声明、v1.0.0 变更记录
├── .github/workflows/
│   ├── ci.yml                           # Push/PR 自动触发：Python 3.10/3.11/3.12 全量测试 + 双模式通关 + Wheel 构建
│   └── release.yml                      # Push tag v* 自动触发：验证并上传 .whl / .tar.gz 至 GitHub Release
├── assets/                              # 自动录制的演示截图（8 张）与 2.0 MB 像素清晰动图 demo_level1_vision.gif
├── scripts/
│   ├── train_local_jev.py               # 可复现的纯 NumPy DAgger 蒸馏训练脚本（生成 23.5 KB 权重）
│   └── capture_demo.py                  # 自动运行双模式并录制里程碑截图与 GIF
├── tests/                               # 13 个自动化用例（物理、视觉 Box、Jev 协议、4 组端到端第一关通关）
└── src/super_mario_jev/
    ├── config.py                        # 物理常数、窗口/HUD 尺寸与 RuntimeConfig 运行参数
    ├── cli.py / __main__.py             # 命令行解析与模块启动入口
    ├── game/                            # 【子系统 1】无版权 Pygame 第一关游戏引擎与 HUD 渲染
    │   ├── level1.py                    # 206×15 经典第一关地图拓扑（地形、水管、深坑、敌人、阶梯、旗杆）
    │   ├── sprites.py                   # 100% 程序化原创像素精灵生成器与高对比度调色板
    │   ├── entities.py                  # 玩家、敌人、蘑菇道具、金币、飘字特效与 AABB 碰撞
    │   ├── engine.py                    # 确定性 60Hz 固定步长物理引擎（支持无头高速模拟与窗口实时渲染）
    │   └── renderer.py                  # 游戏画面渲染器 + 右侧 Jev System One 实时遥测仪表盘 + Vision Box 叠加层
    ├── perception/                      # 【子系统 2】双模式环境感知层（输出统一 14 维特征 + 语义状态）
    │   ├── structured.py                # 结构化感知器（从关卡几何与实体提取语义状态与 14 维向量）
    │   └── vision.py                    # 纯 RGB 帧缓冲视觉检测器（零内存作弊，直接扫描像素输出 Jev Box）
    ├── jev/                             # 【子系统 3】Jev / System One 决策协议与三套本地免费后端
    │   ├── schema.py                    # 严格对齐 `/v1/systemone` 的类型定义（Choice / Noul / Score / Box）
    │   ├── base.py                      # 统一后端抽象接口 SystemOneBackend
    │   ├── local_fast.py                # 校准概率型 System One 基准引擎（<0.03 ms，同时作蒸馏教师）
    │   ├── local_neural.py              # 内置纯 NumPy 14→64→64 多头 System One MLP（~0.1 ms，23.5 KB）
    │   ├── ollama_backend.py            # 真·本地 Ollama `/v1/systemone` 客户端（tev1:0.8b + 战术缓存）
    │   └── factory.py                   # 后端自动探测与 `[B]` 键热切换管理器
    ├── agent/                           # 【子系统 4】问题构造、动作执行器与运行主循环
    │   ├── questions.py                 # 构造标准 System One 并行提问集合（action / must_jump / danger_level）
    │   ├── controller.py                # 决策编排、非阻塞后台线程、变高跳跃与受阻后退助跑控制
    │   └── runner.py                    # 交互式桌面窗口主循环 + 无头评测/录屏主循环
    └── weights/
        └── system_one_mlp.npz           # DAgger 2 轮蒸馏产出的内置权重（23.5 KB，已随 wheel 打包）
```

---

### 1.2 核心数据流与 60Hz 闭环架构

```mermaid
flowchart TD
    subgraph G["1. 游戏世界（60Hz 确定性固定步长）"]
        Engine["GameEngine\n物理 / 碰撞 / 敌人 AI / 旗杆通关"]
        RenderClean["GameRenderer.render_game_only\n渲染干净的 800x480 RGB 画面"]
    end

    subgraph P["2. 双模式感知层（[M] 键实时热切换）"]
        Struct["Structured Mode\n直接扫描前方地形、坑位、敌人"]
        Vision["Vision [BOX] Mode\n纯 RGB 像素分割 -> Jev Box 坐标"]
        Snap["Unified PerceptionSnapshot\n14 维归一化特征 + 语义 state + cache_key + Box 列表"]
    end

    subgraph J["3. Jev / System One 决策层（[B] 键热切换）"]
        Req["SystemOneRequest\nChoice(5动作) + Noul(起跳) + Score(危险度)"]
        B1["local-neural (默认)\n23.5KB 纯 NumPy 多头 MLP (~0.1ms)"]
        B2["ollama (本地大模型)\nPOST localhost:11434/v1/systemone (tev1:0.8b)"]
        B3["local-fast (基准/教师)\n校准概率引擎 (~0.02ms)"]
    end

    subgraph C["4. 动作控制与可视化"]
        Ctrl["JevMarioController\n变高跳按住时长 / 空中微调 / 贴墙后退助跑"]
        HUD["GameRenderer.render_frame\n游戏画布 + Vision Box 叠加 + 右侧概率仪表盘"]
    end

    Engine -->|"Structured"| Struct
    Engine --> RenderClean -->|"Vision (仅 RGB 像素)"| Vision
    Struct --> Snap
    Vision --> Snap
    Snap --> Req
    Req --> B1 & B2 & B3
    B1 & B2 & B3 -->|"SystemOneResponse\nChoice + Noul + Score + Box"| Ctrl
    Ctrl -->|"ActionInput(L, R, Jump, Run)"| Engine
    Ctrl --> HUD
    Engine --> HUD
```

---

### 1.3 逐模块深度解析

#### 模块一：全局配置与入口（[config.py](../src/super_mario_jev/config.py)、[cli.py](../src/super_mario_jev/cli.py)）
- **画布与布局常数**：单瓦片 `TILE_SIZE = 32 px`（16px 复古逻辑像素 × 2 倍放大）；关卡高度 15 格（480 px），其中第 13、14 行为地面；窗口总尺寸 `1140 × 524 px` = 顶部信息条 `44 px` + 左侧游戏视口 `800 × 480 px` + 右侧 Jev HUD `340 × 480 px`。
- **物理调优常数**：
  - 固定时间步 `DT = 1 / 60 s`，无论电脑快慢、无头还是窗口，物理轨迹完全一致。
  - **可变跳跃高度（经典马里奥手感核心）**：起跳初速度 `JUMP_VELOCITY = -590 px/s`；上升期若持续按住跳跃键，重力降至 `GRAVITY_HOLD_JUMP = 980 px/s²`（最大跳高约 `177.6 px ≈ 5.55 格`，可轻松越过 4 格高水管与 3 格宽深坑）；一旦松开跳跃键或开始下落，重力恢复为 `GRAVITY = 1850 px/s²`，实现短跳踩怪与高跳越障的精准区分。
- **`RuntimeConfig` & CLI**：[cli.py](../src/super_mario_jev/cli.py#L13-L83) 暴露 `--backend`、`--mode`、`--ollama-url`、`--ollama-model`、`--manual`、`--headless`、`--sync`、`--decision-interval`、`--record-gif`、`--screenshot-dir` 等全套参数，支持无头自动化评测与桌面交互双场景。

---

#### 模块二：无版权 Pygame 第一关引擎（`src/super_mario_jev/game/`）

1. **关卡设计 — [level1.py](../src/super_mario_jev/game/level1.py)**
   - 构建 `206 × 15` 瓦片地图（`6,592 px` 宽），按经典 1-1 节奏划分 6 个经典区段：
     - **开局与道具区（Col 0–27）**：单问号金币块、含变大蘑菇的 5 连砖阵与首位巡逻蘑菇怪。
     - **四连递增水管区（Col 28–60）**：高度依次为 `2 → 3 → 4 → 4` 格的 4 根绿色水管，管间穿插巡逻怪。
     - **深坑与浮空砖区（Col 61–102）**：Pit 1（2 格宽，Col 67–68）、低矮浮空砖阵（Row 9，故意制造「顶砖落怪」难点）、Pit 2（3 格宽，Col 85–87）。
     - **龟壳巡逻与双层平台区（Col 103–134）**：引入可踩缩壳、可踢滑行撞怪的青色龟壳怪（`shell`）与多层问号平台。
     - **双金字塔阶梯与阶梯深坑（Col 135–176）**：对称 4 级石阶、接 Pit 3（2 格宽，Col 153–154）、第 5 根水管与终段双怪。
     - **终局 6 级冲刺阶梯、旗杆与像素城堡（Col 177–205）**：登上顶阶飞跃触碰 `Col 193` 旗杆，按触碰高度奖励 `500–5,000` 分并自动滑旗走入 `Col 199` 城堡通关。
2. **100% 原创程序化像素精灵 — [sprites.py](../src/super_mario_jev/game/sprites.py)**
   - **零外部图片、零任天堂素材**：全部精灵通过 ASCII 字符矩阵（如 `R`/`B`/`S`/`T`）与 `_render_pixel_grid()` 在内存中动态绘制并缓存于 `SpriteBank`。
   - **为纯 RGB 视觉模式专门设计的色域分离调色板**：
     - 英雄：纯正猩红帽衫 `(232, 34, 34)` + 钴蓝背带裤 `(42, 92, 224)`
     - 蘑菇怪（Walker）：深梅紫 `(158, 38, 138)`；龟壳怪（Shell）：高饱和青蓝 `(20, 194, 210)`
     - 水管：街机翠绿 `(34, 180, 56)`（远景山丘采用低饱和粉青色 `(128, 206, 158)` 且严格裁剪在地面线之上，绝不干扰水管和深坑识别）
     - 地面：暖陶土 `(196, 106, 48)`；阶梯：暖花岗岩 `(156, 136, 116)`；旗帜：荧光翠绿 `(42, 216, 110)`
3. **实体与物理模拟 — [entities.py](../src/super_mario_jev/game/entities.py) & [engine.py](../src/super_mario_jev/game/engine.py)**
   - 分离轴碰撞（先解算 X 轴再解算 Y 轴，杜绝斜角卡墙），加入 `0.08 s` 土狼时间（Coyote Time）提升边缘起跳手感。
   - 完整实现顶砖弹金币、蘑菇道具顶出与变大、大形态受击缩回小形态 + `1.6 s` 无敌闪烁、踩怪弹跳（`STOMP_BOUNCE_VELOCITY = -380`）、龟壳缩壳/踢飞连杀、单向跟随镜头（经典只右不左卷轴）以及 `FLAG_SLIDE → WON` 状态机。
4. **双层渲染与实时 HUD — [renderer.py](../src/super_mario_jev/game/renderer.py)**
   - **刻意拆分两个渲染接口**：
     - `render_game_only(engine)`（[renderer.py#L72-L84](../src/super_mario_jev/game/renderer.py#L72-L84)）：只渲染纯净的 `800 × 480` 游戏画面，供 Vision 模式作为纯粹视觉输入（避免飘字/检测框污染像素检测）。
     - `render_frame(target, engine, hud)`（[renderer.py#L86-L113](../src/super_mario_jev/game/renderer.py#L86-L113)）：合成顶部状态栏、左侧画布 + Vision `Box` 标注框 + 胜负横幅、以及右侧 **Jev System One 实时仪表盘**（展示 `Choice` 5 动作概率条、`Noul` 跳跃概率、`Score` 危险热力条、延迟/调用次数与感知摘要）。

---

#### 模块三：双模式感知层（`src/super_mario_jev/perception/`）

两种模式最终输出**完全同构**的 `PerceptionSnapshot`（包含统一的 **14 维归一化特征向量**、给大模型读的语义 `state_text`、量化缓存键 `cache_key` 和用于画框的 `Box` 列表），因此任意一个 Jev 后端都能无缝接入两种感知模式：

| 特征索引 | 名称 | 归一化含义 |
| :---: | :--- | :--- |
| `0..2` | `on_ground`, `vx_norm`, `vy_norm` | 是否接地、水平速度比率、垂直速度比率 |
| `3..4` | `obs_dist`, `obs_height` | 前方最近实心障碍（水管/石阶）距离（格/10）与相对脚底高度（格/6） |
| `5..6` | `pit_dist`, `pit_width` | 前方最近深坑边缘距离（格/10）与宽度（格/5） |
| `7..9` | `enemy_dist`, `enemy_dy`, `enemy_approach` | 前方最近威胁敌人距离、垂直高度差、是否迎面逼近 |
| `10..11` | `stuck_wall`, `overhead_low` | 是否贴墙停滞（需后退助跑）、头顶 2.5 格内是否有低矮天花板砖块 |
| `12..13` | `flag_dist`, `is_big` | 距终点旗杆距离（格/12）、是否处于大形态 |

1. **Structured 模式 — [structured.py](../src/super_mario_jev/perception/structured.py)**
   - 直接扫描玩家前方 10 格内的瓦片与激活敌人，精确区分“脚下实心墙”与“头顶可穿过浮空砖”，并通过 `build_semantic_state()`（[structured.py#L38-L111](../src/super_mario_jev/perception/structured.py#L38-L111)）将数值压缩为清晰的高信噪比战术文本（供 Ollama `tev1:0.8b` 读取）与量化 `cache_key`。
2. **Pure-RGB Vision (`Box`) 模式 — [vision.py](../src/super_mario_jev/perception/vision.py)**
   - **绝不读取 `engine.enemies` / `engine.level` 等内部对象**：仅接收 `game_surface`，经 `pygame.surfarray.array3d` 2 倍降采样至 `400 × 240 × 3`（纯向量化 NumPy 耗时 `< 1.5 ms`）。
   - 核心算法 `_extract_2d_boxes()`（[vision.py#L29-L84](../src/super_mario_jev/perception/vision.py#L29-L84)）：基于 1D 水平/垂直投影游程与间隙合并（`merge_gap` / `merge_y_gap`），解决人脸缝隙拆分帽子与身体、水管缝隙拆分管口与管身的问题。
   - **6 类目标全部由像素直接检出并输出 Jev 标准 `Box(top, bottom, left, right) ∈ [0, 1]`**：
     - `HERO`（红帽+蓝裤联合掩码）、`PIPE`（街机绿掩码）、`ENEMY`（梅紫蘑菇怪 + 青蓝龟壳怪掩码）、`STAIR`（前方花岗岩石阶列扫描）、`PIT`（地面行 `Row 13..14` 陶土像素缺失检测！）、`FLAG`（翠绿旗帜掩码）。
   - 接地判定与头顶低砖判定也完全基于像素：检查 `HERO` 脚下 4px 是否非天空色、头顶 2.2 格是否出现非天空色。

---

#### 模块四：Jev / System One 协议与三套本地免费后端（`src/super_mario_jev/jev/`）

1. **协议定义 — [schema.py](../src/super_mario_jev/jev/schema.py) & [questions.py](../src/super_mario_jev/agent/questions.py)**
   - 严格复刻 TypeSafe AI Jev 与 Ollama v0.35+ `/v1/systemone` 的核心思想：**不生成废话文本，单次前向推理并行输出 4 种类型化决策原语**：
     - **`Choice` (`action`)**：从 `RUN_RIGHT` / `JUMP_SHORT` / `JUMP_HIGH` / `WAIT_HOLD` / `BACK_OFF` 五选一，返回完整概率分布与置信度 `confidence`。
     - **`Noul` (`must_jump`)**：伯努利 Yes/No 判定，返回 `[0, 1]` 连续起跳概率。
     - **`Score` (`danger_level`)**：4 档有序量表（Safe / Approach / Hazard / Critical），返回概率加权期望分 `[0.0, 3.0]`。
     - **`Box` (`hazard_box`)**：归一化视觉边界框 `[top, bottom, left, right]`。
2. **`local-fast` 校准参考引擎 — [local_fast.py](../src/super_mario_jev/jev/local_fast.py)**
   - 将 14 维特征映射为 5 动作 logit、跳跃 logit 与危险等级高斯分布，再经 Softmax/Sigmoid 输出校准概率（`< 0.03 ms`）。内置“低矮天花板推迟短跳防顶砖”、“空中遇双怪轻刹车防撞脸”、“贴高墙触发 `BACK_OFF` 后退助跑”等实战策略。
3. **`local-neural` 内置纯 NumPy 神经网络 — [local_neural.py](../src/super_mario_jev/jev/local_neural.py) & [train_local_jev.py](../scripts/train_local_jev.py)**
   - **网络结构**：`14 → Linear(64) + SiLU → Linear(64) + SiLU` 共享骨干，末端分出 3 个并行 System One 决策头（5 维 Softmax `Choice` 头 + 1 维 Sigmoid `Noul` 头 + 4 维 Softmax `Score` 头），总参数仅约 5.7K，压缩后 `system_one_mlp.npz` 仅 **`23.5 KB`**！
   - **为什么必须用 DAgger（Dataset Aggregation）训练？** 最初纯离线克隆（Round 0，准确率 97.58%）在 38.8% 处因 1 帧起跳偏移发生分布漂移撞怪；加入 **2 轮 DAgger 在策略采样（On-Policy Rollout）** 后，样本扩充至 111,232 条，Choice 准确率提升至 **99.00%**（Noul MAE `0.0216`，Score MAE `0.0437`），结构化与纯 RGB 视觉双模式均稳定 **100% 通关**，且推理完全不依赖 PyTorch（纯 NumPy 前向耗时 **0.08–0.12 ms**）。
4. **`ollama` 本地真实开源 System One 大模型 — [ollama_backend.py](../src/super_mario_jev/jev/ollama_backend.py)**
   - 直接请求本机 `POST http://localhost:11434/v1/systemone`（模型 `tev1:0.8b`），利用 Ollama 原生共享前缀 KV 缓存并行评估 `action`、`must_jump`、`danger_level`。
   - **核心工程优化（战术状态 LRU 缓存）**：Intel 无 GPU 环境下单次 650-token 前向约需 2.5–3.2 s，不可能每帧 60 次直调。通过将连续画面状态量化为语义战术桶 `cache_key`（如 `structured|GROUNDED|MOVING|PIT_EDGE_IMMEDIATE|...`），真实关卡中约 **39 次不同战术态触发实时神经网络前向推理**，其余 777 次同态帧瞬时命中缓存（有效均延迟 `92.54 ms`），最终以 **2,956 分、踩踏 6 怪** 达成 100% 通关！
5. **后端自动发现与热切换 — [factory.py](../src/super_mario_jev/jev/factory.py)**
   - `--backend auto` 默认启用零配置 60 FPS 的 `local-neural`，启动时静默探测 `localhost:11434/api/tags`，若检测到本地 Ollama 已拉取 `tev1:0.8b`，自动将其加入循环列表，游戏过程中按 `[B]` 键即可无重启热切换三套引擎。

---

#### 模块五：自主控制器、交互主循环与发布工程（`agent/` + `.github/`）
- **[controller.py](../src/super_mario_jev/agent/controller.py)**：
  - 将高层的 5 离散动作 + `Noul` 置信度翻译为底层 60Hz 按键时序：`JUMP_HIGH` 保持跳跃键最多 26 帧；`JUMP_SHORT` 正常保持 9 帧、低天花板下缩短至 5 帧防顶砖；`BACK_OFF` 执行 14 帧后退留出助跑空间；`WAIT_HOLD` 在空中轻微反向点刹防止落点撞怪。
  - **异步防卡死机制**：`local-neural`/`local-fast` 走同步（<0.2 ms）；桌面窗口下切到 `ollama` 时自动启用守护线程异步查询，确保窗口永远维持 60 FPS 不卡顿。
- **[runner.py](../src/super_mario_jev/agent/runner.py)**：封装 `run_windowed()`（完整键盘接管、暂停、热切换）与 `run_headless()`（无头测试、里程碑截图与调色板量化 GIF 录制）。
- **CI / Release 工程**：[.github/workflows/ci.yml](../.github/workflows/ci.yml) 在 Ubuntu 无头环境（`SDL_VIDEODRIVER=dummy`）跨 Python 3.10/3.11/3.12 自动跑全套 `pytest` + CLI 通关检查 + 构建检查；[.github/workflows/release.yml](../.github/workflows/release.yml) 监听 `v*` 标签自动发布制品。

---

## 第二部分：如何将这个项目发布到 Web 作为实验作品？

作为个人展示用的 **Web 实验作品（Interactive AI Lab / Portfolio Piece）**，最核心的评判标准有四个：**首屏打开快（<1 秒）、零服务器成本、手机/电脑打开即能直观看到 AI 在思考并玩游戏、技术亮点一目了然**。

### 2.1 三种 Web 发布路线深度对比

| 维度 | 方案 A：纯静态前端版（HTML5 Canvas + 导出同一份 23.5 KB MLP 权重 JSON）⭐ **强烈推荐** | 方案 B：Pygbag 将现有 Pygame-CE 编译为 WebAssembly | 方案 C：Hugging Face Spaces / 云端 Python 后端推流 |
| :--- | :--- | :--- | :--- |
| **托管平台与成本** | **GitHub Pages / Cloudflare Pages / Vercel（永久 \$0）** | GitHub Pages（永久 \$0） | HF Spaces 免费 CPU（\$0，但会休眠冷启动 30–60s） |
| **首屏加载速度** | **极快（< 150 KB，0.3 秒秒开）** | 较慢（需下载 15–25 MB CPython WASM 运行时，3–8 秒） | 冷启动慢，实时帧率受网络延迟影响 |
| **AI 真实性** | **100% 复用本项目 DAgger 训练的同一份权重**（把 `.npz` 导出成 `system_one_mlp.json`，前端 30 行 JS 做真神经网络前向推理 `< 0.1 ms`） | 需要重写 NumPy/surfarray 为纯 Python 或折腾 wasm32 轮子（容易踩 ABI 坑） | 可直接跑 Python，但 60 FPS 交互操作不跟手 |
| **纯 RGB Vision Box 模式** | **原生支持**（直接 `ctx.getImageData()` 读 Canvas 像素做实时框检测） | `pygame.surfarray` 依赖 NumPy，在 WASM 中支持受限 | 仅适合服务端离线跑完返回 GIF/日志 |
| **本地 Ollama 联动** | **支持彩蛋模式（BYO Local Ollama）**：访客本机若开了 Ollama，前端可直连访客自己的 `localhost:11434/v1/systemone`，作者零算力账单 | WASM 沙箱内受限于异步 fetch，需重写 HTTP 逻辑 | 无法直连访客本机 Ollama |
| **移动端 / 作品集观感** | **顶级**（响应式排版 + 按钮控制 + 实时 Jev JSON 报文面板 + 慢动作调试） | 仅一个固定画布，移动端适配差、字体渲染略糊 | 偏传统表单评测页，交互爽感弱 |
| **改造成本** | 中等（约 1 次迭代即可在仓库新增 `web/` 目录并接入自动部署） | 中等（仍需改造 `async` 主循环、移除 `numpy`/`httpx`） | 低，但体验最差 |

> [!TIP]
> **结论建议**：如果你想把它做成**拿得出手、别人点开链接就会“哇”出来的 Web 实验作品**，强烈推荐 **方案 A（静态 HTML5 Canvas + 复用同一份 23.5 KB 训练权重 JSON + GitHub Pages 自动部署）**！它既保留了本项目作为 Python 桌面包/训练框架的完整核心（单一事实来源：Python 负责训练与评测、导出权重 JSON），又让 Web 端拥有毫秒级打开速度、完整 60 FPS 交互和永久 \$0 托管成本。

---

### 2.2 推荐方案 A 的落地架构（Monorepo 双端同源）

在当前 `super-mario-jev-test` 仓库里直接增加 `web/` 目录与一条权重导出脚本即可，完全不破坏现有 Python 包：

```mermaid
flowchart LR
    Train["Python 训练端\nscripts/train_local_jev.py"] --> NPZ["weights/system_one_mlp.npz\n(Python 桌面端直接加载)"]
    NPZ -->|"scripts/export_web_weights.py\n一键导出 JSON"| JSON["web/public/weights.json\n(~45 KB 同一份神经网络权重)"]
    JSON --> Web["web/ 纯静态交互实验页\nHTML5 Canvas 1-1 引擎 +\nJS 30行 MLP 推理 +\nCanvas getImageData 视觉 Box +\n右侧 Jev 仪表盘 & JSON 实时报文"]
    Web -->|"GitHub Actions 自动部署"| Pages["GitHub Pages / Cloudflare Pages\nhttps://liuyang19900520.github.io/super-mario-jev-test/"]
    Web -.->|"可选彩蛋：访客自连本机"| Ollama["访客本机 Ollama\nhttp://localhost:11434/v1/systemone"]
```

### 2.3 让 Web 实验作品显得像顶级 AI Lab Demo 的 6 个设计要点

1. **打开即自动开跑（Zero-Click Magic）**
   - 访客点开网址不需要先看大段文字或点“开始”，页面打开直接以 **Vision (`Box`) 自动模式** 起跑，画面上 `HERO` / `PIPE` / `ENEMY` / `PIT` 识别框与右侧 `Choice` / `Noul` / `Score` 概率条瞬间动起来。
2. **顶部实验控制台（Lab Control Bar）**
   - 一键切换：`[Auto / 亲自手玩]`、`[Structured / Pure-RGB Vision Box]`、`[0.5x 慢动作 / 1x / 2x 加速]`、`[显示/隐藏检测框]`、`[重开]`，移动端底部附带简洁触屏方向/跳跃按钮。
3. **「实时 System One JSON Inspector」面板（最大技术加分项！）**
   - 很多 AI Demo 只看动画看不出底层怎么思考。在右侧 HUD 下方放一个可展开的实时报文区，动态展示当前帧的 Jev 协议 JSON（`state` + `answers.action` + `answers.must_jump` + `answers.danger_level` + `answers.hazard_box` + `latency_ms`），一眼展示 **System One 快速决策范式** 与传统 LLM 逐字生成的本质差异！
4. **「连你自己的本地 Ollama `tev1:0.8b`」可选开关**
   - 提供一个折叠配置项，默认走浏览器内置的 `23.5 KB` 蒸馏权重（秒开、零依赖）；如果硬核开发者在本机启用了 `OLLAMA_ORIGINS="*" ollama serve`，可以直接在网页里输入 `http://localhost:11434` 体验真·本地大模型接管网页里的马里奥。
5. **同页呈现「实验原理 + 实测对比卡片 + 桌面端下载」**
   - 画布下方放精简的双语实验说明（架构图、我们实测的 `local-neural` vs `ollama tev1:0.8b` 通关对比表、Clean-Room 版权声明，以及指向 GitHub Release `v1.0.0` `.whl` 和源码仓库的按钮）。
6. **GitHub Pages 一键自动化 + 仓库 Homepage 挂载**
   - 新增 `.github/workflows/pages.yml`：每次推送到 `main` 自动部署 `web/` 到 GitHub Pages（`https://liuyang19900520.github.io/super-mario-jev-test/`）。
   - 同时把该网址挂到 GitHub 仓库的 `Website / Homepage` 栏与 `README.md` 首行 **`[▶ Live Web Demo]`** 徽章上，形成 **“Web 在线试玩 + Python 本地 Ollama 进阶 + GitHub Release 发行包”** 的完整闭环。

---

### 2.4 最小落地步骤清单（如你决定采用方案 A）

1. 新增 `scripts/export_web_weights.py`：把 `system_one_mlp.npz` 导出为紧凑 JSON（保留 4 位小数约 ~45 KB）。
2. 在 `web/` 目录下用零构建/极简 Vite+TS（或纯原生 ES Module 零打包依赖）移植 `level1.py` 地图、`sprites.py` 程序化像素渲染、`engine.py` 60Hz 物理、`vision.py`（基于 `ImageData`）、`local_neural.py`（纯 `Float32Array` MLP 前向）及 Jev 仪表盘 + JSON Inspector。
3. 增加可选的 `OllamaClient`（浏览器 `fetch` 直连访客本机 `localhost:11434/v1/systemone`，含超时与自动回退）。
4. 配置 `.github/workflows/pages.yml` 并开启仓库 GitHub Pages，自动发布上线并在浏览器实测 100% 通关与视觉呈现。
