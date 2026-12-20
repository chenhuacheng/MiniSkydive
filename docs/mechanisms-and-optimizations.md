# MiniSkydive 机制梳理与优化记录（截图 · 速度控制 · Memory · 连接复用）

本文基于 MiniSkydive 源码（分支 `chc_miniskydive`，合并上游 `bb66330` 后的 `9ada9da`）与本机实测数据整理，说明四大机制的工作方式、当前实测阈值、已实施的优化项以及后续可优化空间。

- 环境：macOS arm64、Python 3.14（App Support venv）、直连网络（不走代理）
- 主要模型：`deepseek-flash`（`https://api.deepseek.com/v1`）；对比模型：`hy4-flash`（tokenlink 网关）
- 实测时间：2026-12-19 ~ 2026-12-20
- 相关提交：`cedd453`（ClickState 修复、连接复用修复与开关、配置覆盖）、`9ada9da`（合入上游 main）、`bd5019a`（基准报告）
- 配套基准报告：[bench-2026-12-20-chc_miniskydive.md](bench-2026-12-20-chc_miniskydive.md)

## 一、总体架构

![MiniSkydive 架构与延迟链路](assets/architecture-overview.svg)

- **macOS App（Swift）**：`MicCaptureEngine`（AVAudioEngine + 系统 AEC，48k→24k PCM16，40ms 块）、`ScreenCaptureEngine`（ScreenCaptureKit，变化门控 JPEG）、`QuartzActionExecutor`（CGEvent 注入，含 ClickState 修复）、`SkydiveSessionClient`（本机 WebSocket）。
- **Python brain（FastAPI/uvicorn，127.0.0.1:8790）**：语音链路（VAD/ASR/早执行）、会话与屏幕变化监控、Agent 主循环（fast 流式动作 → reflect 决策）、append-only 上下文记忆、执行器回退、LLM 客户端（httpx 连接池 + SSE 流式）。
- **外部模型**：OpenAI 兼容 `/chat/completions`（DeepSeek、hy4-flash、本地 llama-server 等）。

## 二、截图策略：变化门控 + 按需拉帧

**1）App 采集层（`ScreenCaptureEngine.swift`）**

- `SCStream` 以 8 fps 采样（`minimumFrameInterval=1/8s`），输出前还有：
  - 最小间隔 **0.22s**（约 4.5fps 上限，`minIntervalSeconds`）；
  - **变化门控**：64×36 灰度网格 diff（阈值 15），变化 tiles **≥0.4% 才发帧**，否则只在 **每 2 秒心跳**时发一帧，首帧必发；
  - **掩码**：diff 忽略菜单栏第 0 行（时钟/网速）和底部中间（x 22–78%、y≥76%）的悬浮条区域，避免 App 自身 UI 误触发；
  - 编码前裁剪：长边 **1280px**、**JPEG q≈0.58**，默认排除 MiniSkydive 自身窗口。
- 实测落盘帧（1280×826）：**平均 109KB / 中位 135KB / p90 154KB**。
- 另有按需通道：`captureFreshFrame()`（`SCScreenshotManager.captureImage`）为动作后校验专门拉一张“现在”的帧。

**2）传输与触发层（`skydive_session.py`）**

- 帧经本机 WS 二进制帧上传（帧头 `kind/ts/seq`，`kind=1` 截屏、`kind=2` 24k 音频）；心跳帧与变化帧都只走回环，不产生云端流量、不调模型。
- **空闲（idle）且 Live 开启**：`ratio ≥ 3%` 且距上次 ≥0.6s、不在说话/动作冷却（0.8s）内，才触发一次 `watch fast check`；**连续 3 次 noop 后退避为 15% / 6s**；**连续 6 次 noop 后只在 ≥18% 变化时做零 LLM 的后台归档**。
- **任务活跃中**：只把变化帧（≥1.2%、间隔 ≥0.12s，缓存上限 24 帧、字节相同去重）推进 `_live_stream_frames`；`wait` 动作会被 `live_stream_event` / `speech_event` 立刻唤醒。

**3）推理附着层（`runtime.py` + `llm/client.py`）**

- 每个 fast 步骤默认只 attach **1 张当前截图**。
- 仅 wait 期间检测到连续动画（多帧变化）才做**时序多帧输入**：`_sample_motion_frames` 最多均匀取 **5 帧**，中间帧压到 **640px / JPEG q50**，最后一帧保留 **1280 全分辨率**用于像素定位。
- **帧复用省 token**：语音任务若 2s 内有缓存帧且屏幕 diff < 1.5%，直接复用旧帧（字节一致还能让 KV 前缀缓存命中）；`early_partial` 用 <3s 的帧；动作后拉 on-demand fresh frame（超时 400ms 再回流向新帧）。
- 图片 token 的上下文估算公式：`max(512, min(1600, w*h // 600))`；实测 DeepSeek 带 1 张 1280×826 图的 prompt 为 **673 token**（纯文本 26 token）。

## 三、速度控制：把等待叠到说话与生成期间

- **语音链路**：24k→16k 重采样 → Silero ONNX VAD（30ms 帧、hangover 300ms）→ SenseVoice-Small int8 partial（20–70ms 一轮）→ final 后过滤填充词再启动任务。
- **早执行（partial speculation）**：未说完时就用 partial 文本推测执行 1 个安全准备动作（零 LLM 的 instant 规则：`open_app` / `open_url` / overlay 清理；否则做 LLM 推测）。
- **流式动作**：`stream_fast_action` 逐行解析并立即执行动作，不等整段生成结束；一个 burst 最多 12 步。
- **事件唤醒 wait**：`wait` 期间被新帧或语音事件 <1ms 唤醒（语音优先），不会盲等超时。
- **reflect 关思考**：`reasoning_effort=none`（DeepSeek 实测有效，并同步把 `enable_thinking=False` 发给只认该开关的本地模板），reflect 从 ~2.3s 降到 0.4–1.0s。
- **KV 预热**：窗口 rollover 后后台 `prefill_cache` 预热新前缀。
- **实测延迟参考**（DeepSeek `deepseek-flash`，直连）：fast 单步 TTFT 热态 0.33–0.9s、decode ~160 tok/s、带图 prefill ~1.4–1.9k tok/s；hy4-flash fast TTFT 1.1–1.5s、decode ~150–180 tok/s。TTFT 是端到端延迟的主导项。

## 四、Memory：append-only 前缀 + 旧图回收

![四大机制框图](assets/mechanisms-overview.svg)

- **只追加回合**：`SharedKVCacheMemory32K` 维护只追加的 user/assistant 回合，保证 KV 前缀 100% 对齐。
- **窗口与驱逐**：`max_tokens=131072`（按 `/models` 探测自动 clamp）；到 0.90 触发驱逐并压缩摘要，目标压到 50%；rollover 后后台 prefill 预热。
- **旧图裁剪**：任务结束且 `attached_images > 6` 时 `prune_old_images(keep_recent_frames=3)` 只保留最近 **3 帧**图片字节，更早回合保留 `[archived img seq=...]` 引用（原图仍在磁盘 `history.txt`，可 `recall_history` 查）。
- **图片去重上传**：`llm/client.py` 的 `_compress_images` 协议：若网关 `/_dedup_health` 返回 `image_dedup:true`，已上传的图换成 `cache://<sha256>` 引用；实测 tokenlink 与 DeepSeek 均返回 404（未启用）。
- **静默 watch `noop` 不再写 Memory（上游 `d3b9523`）**：proactive watch 与 `early_partial` 的首个 fast 探测改为 `messages_with_ephemeral_user()` 临时消息，仅当真正执行动作时才提交历史；静默 `noop` 不污染上下文、不打断 KV 前缀。proactive `say` 播报后由 System 2 清理已解决的 watch 状态。

**实测（连续 5 次 proactive watch，每次带 1280×826 截图，全返回 noop，DeepSeek）**：

| 5 次 noop 后 | 合并前 `cedd453` | 合并后 `9ada9da` |
|---|---|---|
| `prompt_tokens`（API 返回） | 3793 → **7025**（+85%，每次 +808） | **3793 恒定**（+0） |
| rolling memory 回合数 | 2 → **10** | **0** |
| 上下文图片数 | 1 → **5** | **0** |
| 上下文估算 token | 4841 → **11905** | **3075 恒定** |
| fast TTFT 均值（含首冷） | 669 ms | 452 ms |

## 五、传输与连接复用机制及优化

**链路分层**

- App↔brain：本机回环 WebSocket（127.0.0.1:8790），亚毫秒级，无丢包/抖动；**不需要 WebRTC**（WebRTC 面向有损/NAT 场景，且音视频有损压缩会损失小字清晰度）。
- App↔模型：`UnifiedDualModeLLM` 内 `httpx.AsyncClient` 连接池；同一 runtime/`for_session` 共享同一池；httpx 默认 `http2=False` 且 venv 无 `h2` 包 → 走 **HTTP/1.1 keep-alive**。

**实测的超时与复用率**

| 项目 | 结果 |
|---|---|
| 服务端支持 | 两家 ALPN 均协商 `h2 / TLS1.3`；HTTP/1.1 响应 `Connection: keep-alive`（DeepSeek：openresty；hy4：APISIX/3.18.0） |
| 客户端默认超时 | `httpx.DEFAULT_LIMITS`：`keepalive_expiry=5.0s`（空闲 >5s 客户端主动关连接） |
| 服务端空闲超时 | DeepSeek：58s 仍复用，60s 起新连（约 **60s**）；hy4：60s 仍复用，75s 已断（**60–75s** 之间） |
| 旧代码实际复用率 | 真实序列 11 次调用仅 3 次复用（**27%**）；fast 步骤 3/8、reflect 0/3 |
| 原因 | ① `stream_fast_action` 读到 `[DONE]` 即 `break` 退出 `async with`，响应体未读到 EOF → 连接被丢弃；② httpx 默认 5s 过期 |

**修复（开关 `SKYDIVE_LLM_CONN_REUSE`，默认 `1`；`LLMConfig.conn_reuse` / `conn_keepalive_expiry_s=50.0`）**

1. 收到 `[DONE]` 后继续把 SSE 流读到 EOF，让连接干净归还连接池（关闭开关时保持旧的提前 break 行为）。
2. `httpx.Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=50.0)`（低于服务端 ~60s 空闲断开点）。
3. fast / reflect 在 `conn_reuse=True` 且尚未产出内容（`attempt==0`）时，对失效池连接重试一次（防止边界 stale socket 报 `RemoteProtocolError`）。

**A/B 实测**（2 任务 ×（3 fast + 1 reflect），步间 0.4s，任务间 6s 空闲，带 1280×826 截图）：

| 模式 | 模型 | 连接复用率 | 错误 | fast TTFT 均值 | 新建连接握手均值 |
|---|---|---|---|---|---|
| `conn_reuse=0`（旧行为） | deepseek-flash | 0/8 (0%) | 0 | 467 ms | 66 ms/次 |
| `conn_reuse=1`（修复） | deepseek-flash | **7/8 (88%)** | 0 | 530 ms* | 67 ms（仅首次） |
| `conn_reuse=0`（旧行为） | hy4-flash | 0/8 (0%) | 0 | 1434 ms | 152 ms/次 |
| `conn_reuse=1`（修复） | hy4-flash | **7/8 (88%)** | 0 | 1244 ms | 124 ms（仅首次） |

\* 模型侧波动大：TTFT 均值在两次运行里分别出现 deepseek 1044→508 ms / 467→530 ms，hy4 1434→1244 ms / 1432→1240 ms；复用率 0/8→7/8 与握手耗时（DeepSeek ~66–70ms、hy4 ~124–154ms/次）是稳定收益。

## 六、优化项目清单

**已实施（本分支）**

| 项目 | 效果/数据 |
|---|---|
| 连接复用修复 + 开关（`conn_reuse`） | 复用率 0/8 → 7/8（88%）；每步省 66–154ms 建连握手；3 个新单测 + 真实 API A/B |
| `reasoning_effort=none`（fast/reflect）+ reflect `enable_thinking` 跟随 | fast 首 token 从 ~1.4s 降到 0.33–0.9s；reflect 4/4 JSON 合法、0 思考泄漏 |
| ClickState 修复（合成鼠标 down/up 始终写 `kCGMouseEventClickState ≥1`） | 修复企业微信等自绘控件点击无效 |
| ASR 强制中文（`SKYDIVE_ASR_LANGUAGE=zh`） | 消除中文语音被识别成日/韩乱码片段 |
| 用户级 `.env.local` / `llm_api_key.txt`（签名包外） | 切模型/坐标/语言/开关不需改 `.app` 包、不掉 TCC 权限 |
| 合入上游 `d3b9523` ephemeral watch noop | 5 次 watch noop：prompt_tokens 零增长（旧 +85%）、Memory 0 回合/0 图（旧 10 回合/5 图） |
| 合入上游 token/URL 非 ASCII 清洗、macOS CWD 防护、`/v1/shutdown`、`clock.report` 真实分段计时 | 稳定性与可观测性提升 |

**待优化（按收益排序）**

| 优先级 | 方向 | 依据 / 做法 |
|---|---|---|
| 高 | 任务中途裁剪历史截图 | 两家 API 都不支持 `cache://` 去重（404），`prune_old_images` 只在任务结束后执行；第 N 步请求仍重传前 N-1 张 base64 图（约 110KB/张，约 500–800 token/张）。可在任务中途保留最近 2–3 帧滚动裁剪，需 A/B 验证成功率 |
| 高 | 语音 partial 反复打断策略 | `submit_partial_speech` 每条 partial 都会 `stop_current`，日志大量 `# interrupted by user before any action executed`；可改为队列/稳定阈值后再抢占 |
| 中 | 截屏分辨率/质量下调 | 1280/q60 → 1024 可使单帧字节与图像 token 按面积降约 35%，需验证点击精度（当前误差余量 5–15px） |
| 中 | 启动/空闲后连接预热 | 服务端空闲 ~60s 断开（客户端 50s 过期）；可在启动后发 1-token 预热请求，或按空闲时长判断补一次 ping |
| 中 | `reflect_mode` 按需执行 | 当前 `always`，简单 done 任务可跳过或异步校验，省 0.4–1.6s/任务 |
| 中 | 动作协议白名单 + 纠错 | 防模型输出 `escalate`/`run_bash` 等非标准动词不执行 |
| 低 | VAD 阈值放宽（上游 `config.toml`：`speech_dbfs -42→-50`、`silero_threshold 0.60→0.50`） | 低音量麦克风更友好；需新 dmg 或改包重签 |
| 低 | 空闲 2s 心跳帧本地流量 | 约 110KB/2s 回环 WS 流量（不进云端/模型），可拉长心跳或改为变化帧 + 拉取补帧 |
| 不做 | App↔brain 换 WebRTC | 本机回环 WS 已零开销；真正值得等的是模型侧持久会话/服务端 KV/流式视觉输入类接口 |

## 七、复现与测试

- 单测：`pytest -q` → **114 passed / 1 failed**（失败项为 `test_strict_windows_simulation`，缺 `dist/MiniSkydive-Windows-x64-Setup.exe`，合并前即存在）；连接复用测试在 `tests/test_conn_reuse.py`（本地 chunked-SSE 假服务器覆盖开/关复用与 stale 重试）。
- 基准脚本（本机 `/tmp`）：`bench_conn_reuse_ab.py`（连接复用 A/B）、`bench_watch_ephemeral.py`（watch noop 对比，旧代码用 `git worktree cedd453`）、`bench_tps.py`（TTFT/TPS）。
- 数据来源：本文第四、五节表格与 `docs/bench-2026-12-20-chc_miniskydive.md` 一致。
