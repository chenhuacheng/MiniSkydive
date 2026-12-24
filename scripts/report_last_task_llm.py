#!/usr/bin/env python3
"""Print per-step LLM telemetry (TTFT, TPS, request/response ids, usage, images) for the latest task.

Data source: ~/Library/Application Support/Skydive-Agent/runs/desktop/events.jsonl
  - user_input starts a task boundary (or pass --since-ts 'YYYY-MM-DD HH:MM:SS')
  - fast_action / reflection events carry ttft_ms, llm_ms, prompt_tokens, completion_tokens,
    cached_tokens, prompt_images, request_id, response_id (added 2026-12-24).
Older events lack the new fields; those columns show '-'.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

DEFAULT_EVENTS = Path.home() / "Library/Application Support/Skydive-Agent/runs/desktop/events.jsonl"


def parse_ts(s: str) -> dt.datetime:
    return dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S.%f")


def fmt(v, nd=1):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default=str(DEFAULT_EVENTS))
    ap.add_argument("--since-ts", default="", help="Only consider events at/after 'YYYY-MM-DD HH:MM:SS(.mmm)'")
    ap.add_argument("--all", action="store_true", help="Do not stop at the last user_input boundary")
    args = ap.parse_args()

    p = Path(os.path.expanduser(args.events))
    if not p.exists():
        print(f"events file not found: {p}", file=sys.stderr)
        return 1
    evs = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            evs.append(json.loads(line))
        except Exception:
            continue
    if not evs:
        print("no events")
        return 0

    if args.since_ts:
        since = parse_ts(args.since_ts if "." in args.since_ts else args.since_ts + ".000")
        run = [e for e in evs if parse_ts(e["ts_str"]) >= since]
        start_desc = args.since_ts
    else:
        # Latest task window: from the most recent user_input (kind == user_input) to end of file.
        idx = None
        for i in range(len(evs) - 1, -1, -1):
            if evs[i].get("kind") == "user_input":
                idx = i
                break
        if idx is None or args.all:
            run = evs
            start_desc = "file start"
        else:
            run = evs[idx:]
            start_desc = evs[idx].get("ts_str", "?")

    steps = [e for e in run if e.get("kind") in ("fast_action", "reflection")]
    if not steps:
        print(f"no fast_action/reflection events in window (since {start_desc})")
        return 0

    ui = [e for e in run if e.get("kind") == "user_input"]
    prev_done = parse_ts(ui[0]["ts_str"]) if ui else parse_ts(steps[0]["ts_str"])

    hdr = (
        f"{'step':>4} {'kind':<5} {'done@':<12} {'TTFT':>7} {'llm_ms':>7} {'dec_ms':>6} {'ct':>4} "
        f"{'TPS':>6} {'pt':>6} {'cached':>6} {'imgs':>4} {'wall':>6}  {'request_id':<36} {'response_id':<32} action"
    )
    print(f"window since {start_desc}   events={len(run)}  ({len(steps)} LLM calls)")
    print(hdr)
    print("-" * len(hdr))
    ttfts, tps_list, walls = [], [], []
    for e in steps:
        kind = "fast" if e.get("kind") == "fast_action" else "refl"
        ttft = e.get("ttft_ms")
        llm_ms = e.get("llm_ms")
        dec = (llm_ms - ttft) if (isinstance(llm_ms, (int, float)) and isinstance(ttft, (int, float))) else None
        ct = e.get("completion_tokens")
        tps = None
        if isinstance(ct, int) and isinstance(dec, (int, float)) and dec > 0 and ct > 1:
            tps = (ct - 1) / (dec / 1000.0)
        done_ts = parse_ts(e["ts_str"])
        wall = (done_ts - prev_done).total_seconds() * 1000.0
        prev_done = done_ts
        action = (e.get("raw") or e.get("decision", {}).get("next_action_plan") or "").replace("\n", " / ")[:70]
        if kind == "fast":
            if isinstance(ttft, (int, float)):
                ttfts.append(ttft)
            if tps is not None:
                tps_list.append(tps)
            walls.append(wall)
        print(
            f"{e.get('step', 0):>4} {kind:<5} {e['ts_str'][11:23]:<12} {fmt(ttft):>7} {fmt(llm_ms):>7} {fmt(dec):>6} "
            f"{fmt(ct):>4} {fmt(tps):>6} {fmt(e.get('prompt_tokens')):>6} {fmt(e.get('cached_tokens')):>6} "
            f"{fmt(e.get('prompt_images')):>4} {wall:>6.0f}  {str(e.get('request_id') or '-'):<36} "
            f"{str(e.get('response_id') or '-'):<32} {action}"
        )

    print()
    if ttfts:
        avg = sum(ttfts) / len(ttfts)
        print(
            f"fast calls: n={len(ttfts)}  TTFT avg={avg:.1f}ms min={min(ttfts):.1f} max={max(ttfts):.1f} "
            f"sum={sum(ttfts)/1000:.1f}s"
        )
        if tps_list:
            print(f"decode TPS (completion_tokens-1)/(llm_ms-ttft_ms): avg={sum(tps_list)/len(tps_list):.1f} min={min(tps_list):.1f} max={max(tps_list):.1f}")
        else:
            print("decode TPS: - (events lack llm_ms/completion_tokens; only available for runs after the 2026-12-24 telemetry patch)")
        if walls:
            print(f"per-step wall (prev done -> this done): sum={sum(walls)/1000:.1f}s avg={sum(walls)/len(walls):.0f}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
