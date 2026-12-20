# Benchmark report — watch `noop` ephemeral memory & LLM connection reuse

- Date: 2026-12-20
- Branch: `chc_miniskydive` (merge commit `9ada9da`, upstream main `bb66330`)
- Baseline for comparison: `cedd453` (before merging upstream `bb66330`)
- Machine: macOS arm64, Python 3.14 (App Support venv), direct network (no proxy)
- Models: `deepseek-flash` at `https://api.deepseek.com/v1` (and `hy4-flash` at tokenlink for the connection-reuse A/B)
- Credentials are NOT included; both harnesses read keys from environment / local files outside the repo.

## 1. Proactive screen-watch `noop` polls: ephemeral vs. persisted (upstream `d3b9523`)

Method: one fresh `SkyDiveRuntime` (dry-run executor, `proactive_screen_watch=True`, no prior
memory), 5 consecutive `submit_screen_watch(frame, change_ratio=0.05)` calls against the real
DeepSeek API with a 1280x826 mock screenshot each time. Every call returned `noop`.
Harness: `/tmp/bench_watch_ephemeral.py` (uses `MS_SRC` to select old vs. new source tree).

### Before (`cedd453`): each watch `noop` is appended to rolling memory

| # | status | prompt_tokens | cached_tokens | kept_turns | attached_images | estimated_tokens | TTFT (ms) | total (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | noop | 3793 | 2816 | 2 | 1 | 4841 | 815 | 1231 |
| 2 | noop | 4601 | 3712 | 4 | 2 | 6607 | 431 | 513 |
| 3 | noop | 5409 | 4480 | 6 | 3 | 8373 | 865 | 941 |
| 4 | noop | 6217 | 5376 | 8 | 4 | 10139 | 686 | 777 |
| 5 | noop | 7025 | 6144 | 10 | 5 | 11905 | 550 | 620 |

### After (merged `9ada9da`): silent watch `noop` stays ephemeral

| # | status | prompt_tokens | cached_tokens | kept_turns | attached_images | estimated_tokens | TTFT (ms) | total (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | noop | 3793 | 2816 | 0 | 0 | 3075 | 344 | 1006 |
| 2 | noop | 3793 | 2816 | 0 | 0 | 3075 | 625 | 629 |
| 3 | noop | 3793 | 2816 | 0 | 0 | 3075 | 503 | 513 |
| 4 | noop | 3793 | 2816 | 0 | 0 | 3075 | 387 | 460 |
| 5 | noop | 3793 | 2816 | 0 | 0 | 3075 | 401 | 459 |

### Summary

| metric after 5 noop polls | before (`cedd453`) | after (`9ada9da`) | delta |
|---|---|---|---|
| prompt_tokens (API-reported) | 3793 → 7025 (+85%, +808/call) | 3793 → 3793 (+0) | no growth |
| rolling memory turns | 10 | 0 | not polluted |
| attached_images in context | 5 | 0 | no images retained |
| context estimated_tokens | 4841 → 11905 (+7064) | 3075 (constant) | -8830 tokens by 5th poll |
| TTFT avg (n=5, 1st cold included) | 669 ms | 452 ms | -32% (mostly from smaller prompt) |

Every subsequent user task used to inherit all those noop screenshots/turns in its prompt; after
the merge the rolling KV prefix stays untouched and the noop frames exist only on disk.

## 2. LLM keep-alive connection reuse toggle (`conn_reuse`: `0` legacy vs `1` fixed)

Method: real `UnifiedDualModeLLM`, sequence = 2 tasks x (3 `fast` + 1 `reflect`) with 1280x826
image on fast calls, 0.4 s between calls and 6 s idle between tasks (longer than httpx's default
5 s `keepalive_expiry`). Run on merged `9ada9da`, toggle via `LLMConfig(conn_reuse=...)`.
Harness: `/tmp/bench_conn_reuse_ab.py`.

| mode | provider | connections reused | errors | fast TTFT avg (ms) | fast total median (ms) | new-conn handshake avg (ms) |
|---|---|---|---|---|---|---|
| `conn_reuse=0` (legacy) | deepseek-flash | 0/8 (0%) | 0 | 467 | 510 | 66 |
| `conn_reuse=1` (fixed) | deepseek-flash | 7/8 (88%) | 0 | 530 | 520 | 67 (first call only) |
| `conn_reuse=0` (legacy) | hy4-flash | 0/8 (0%) | 0 | 1434 | 1490 | 152 |
| `conn_reuse=1` (fixed) | hy4-flash | 7/8 (88%) | 0 | 1244 | 1346 | 124 (first call only) |

- Reuse rate is stable: in both runs (pre-merge and post-merge) legacy = 0/8, fixed = 7/8 (88%);
  the only NEW connection is the first cold call; the 6 s idle gap is survived with
  `keepalive_expiry=50s` (server idle timeout measured ~60 s for DeepSeek, 60-75 s for hy4).
- Handshake saved per new connection: ~66-70 ms (DeepSeek) / ~124-154 ms (hy4).
- Fast TTFT averages are noisy across runs because of provider-side variance (an earlier
  pre-merge run measured deepseek 1044 -> 508 ms and hy4 1432 -> 1240 ms on the same sequence).

Toggle: `SKYDIVE_LLM_CONN_REUSE=1` / `0` (default `1`), or `LLMConfig(conn_reuse=False)`.

## 3. Regression tests

`pytest -q` on merged `chc_miniskydive`: **114 passed, 1 failed** — the single failure is the
pre-existing `test_strict_windows_simulation::test_compiled_windows_exe_pe64_headers_and_zero_secrets`
(expects `dist/MiniSkydive-Windows-x64-Setup.exe`, a Windows build artifact not present on macOS).
New tests added on this branch: `tests/test_conn_reuse.py` (local chunked-SSE server verifies
reuse on/off + stale connection retry + env toggle) and reasoning-effort assertions in
`tests/test_llm_dual_mode.py`.
