#!/usr/bin/env python3
"""Summarize a Shallow Infra Chrome Trace JSON from the command line.

Usage:
  python3 tools/timeline_summary.py trace.json [--top 20]

Reports:
  - CPU/GPU lane overview (thread/stream names and span counts)
  - Aggregated GPU kernel durations by name per GPU stream
  - Aggregated CPU span durations by name per CPU thread (wall-inclusive)
"""
import argparse
import collections
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace", type=Path)
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()

    data = json.loads(args.trace.read_text(encoding="utf-8"))
    events = data.get("traceEvents", data if isinstance(data, list) else [])
    meta = {}
    for e in events:
        if e.get("ph") == "M" and e.get("name") == "thread_name":
            meta[(e.get("pid"), e.get("tid"))] = e.get("args", {}).get("name", "")

    cpu = [e for e in events if e.get("ph") == "X" and e.get("pid") == 1]
    gpu = [e for e in events if e.get("ph") == "X" and e.get("pid") == 2]
    print(f"events={len(events)} cpu_spans={len(cpu)} gpu_spans={len(gpu)} "
          f"otherData={data.get('otherData', {})}")

    print("\n== CPU lanes (inclusive wall duration by span name) ==")
    by_cpu = collections.defaultdict(list)
    for e in cpu:
        by_cpu[e["tid"]].append(e)
    for tid in sorted(by_cpu):
        evs = by_cpu[tid]
        agg = collections.defaultdict(lambda: [0, 0.0])
        for e in evs:
            a = agg[(e.get("cat", ""), e["name"])]
            a[0] += 1
            a[1] += float(e.get("dur", 0))
        total = sum(float(e["dur"]) for e in evs if e["name"] == "forward")
        label = meta.get((1, tid), f"tid={tid}")
        print(f"\n[{label}] spans={len(evs)}" + (f" forward_total_ms={total / 1000:.2f}" if total else ""))
        for (cat, name), (n, dsum) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:args.top]:
            print(f"  {cat + '.' if cat else ''}{name:<28} count={n:<7} sum_ms={dsum / 1000:10.3f} mean_us={dsum / n:9.2f}")

    print("\n== GPU streams (device-side interval duration by kernel/op) ==")
    by_gpu = collections.defaultdict(list)
    for e in gpu:
        by_gpu[e["tid"]].append(e)
    for tid in sorted(by_gpu):
        evs = by_gpu[tid]
        t0 = min(float(e["ts"]) for e in evs)
        t1 = max(float(e["ts"]) + float(e.get("dur", 0)) for e in evs)
        agg = collections.defaultdict(lambda: [0, 0.0])
        for e in evs:
            a = agg[e["name"]]
            a[0] += 1
            a[1] += float(e.get("dur", 0))
        busy_ms = sum(float(e.get("dur", 0)) for e in evs) / 1000.0
        label = meta.get((2, tid), f"stream={tid}")
        print(f"\n[{label}] intervals={len(evs)} span_window_ms={(t1 - t0) / 1000:.2f} sum_dur_ms={busy_ms:.2f}")
        for name, (n, dsum) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:args.top]:
            print(f"  {name:<36} count={n:<7} sum_ms={dsum / 1000:10.3f} mean_us={dsum / n:9.2f}")


if __name__ == "__main__":
    main()
