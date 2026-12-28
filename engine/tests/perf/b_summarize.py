#!/usr/bin/env python3
"""Summarize W9-B campaign run dirs into one JSON record per run and a
Markdown comparison table.  Stdlib only.

Usage:
  b_summarize.py <run_dir> [<run_dir> ...]
  b_summarize.py --root <docs/reports/w9_b_runs> [--labels a,b,c] [--md out.md]
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

FORWARD_RE = re.compile(
    r"\[engine\] token=(\d+) pos=(\d+) forward_ms=([0-9.]+) "
    r"gpu_calls=(\d+) cpu_calls=(\d+)")
TOTAL_RE = re.compile(r"\[engine\] total ([0-9.]+) ms")
GENIDS_RE = re.compile(r"\[engine\] generated ids:\s*(.*)")


def load_json(p: Path):
    try:
        return json.loads(p.read_text(errors="replace"))
    except Exception:
        return None


def median(xs):
    return round(statistics.median(xs), 2) if xs else None


def parse_stderr(text: str):
    fws = []
    total = None
    ids = None
    for line in text.splitlines():
        m = FORWARD_RE.search(line)
        if m:
            fws.append({"token": int(m.group(1)), "pos": int(m.group(2)),
                        "ms": float(m.group(3))})
            continue
        m = TOTAL_RE.search(line)
        if m:
            total = float(m.group(1))
        m = GENIDS_RE.search(line)
        if m:
            ids = [int(x) for x in m.group(1).split() if x.lstrip("-").isdigit()]
    pre = [f["ms"] for f in fws if f["pos"] < 5]
    dec = [f["ms"] for f in fws if f["pos"] >= 5]
    f5 = next((f["ms"] for f in fws if f["pos"] == 4), None)
    return {
        "n_forwards": len(fws),
        "prefill_ms_median": median(pre),
        "decode_ms_median": median(dec),
        "f5_ms": round(f5, 2) if f5 is not None else None,
        "prefill_ms": [round(x, 2) for x in pre],
        "decode_ms": [round(x, 2) for x in dec],
        "total_ms": total,
        "generated_ids": ids,
    }


def pool_buckets(stats: dict):
    rt = (stats or {}).get("runtime", {}) if isinstance(stats, dict) else {}
    mem = rt.get("memory", {}) or {}
    buckets = {}
    for p in mem.get("pools", []) or []:
        name = p.get("name", "")
        if name.startswith("w4_expert_"):
            b = "expert"
        elif name == "w5_compat_scratch":
            b = "compat"
        elif "workspace" in name:
            b = "workspace"
        elif name.startswith("w4_kv_"):
            b = "kv"
        else:
            b = "other"
        d = buckets.setdefault(b, {"pools": 0, "capacity_b": 0, "used_b": 0,
                                    "live_leases": 0})
        d["pools"] += 1
        d["capacity_b"] += int(p.get("capacity_bytes", 0))
        d["used_b"] += int(p.get("used_bytes", 0))
        d["live_leases"] += int(p.get("live_leases", 0))
    return buckets, mem


def vram_peak(run_dir: Path):
    f = run_dir / "vram_samples.txt"
    peak = 0
    if f.exists():
        for line in f.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                peak = max(peak, int(parts[1]))
    return peak


def summarize(run_dir: Path):
    man = load_json(run_dir / "manifest.json") or {}
    stats = load_json(run_dir / "stats.json")
    err = (run_dir / "stderr.log").read_text(errors="replace") if (run_dir / "stderr.log").exists() else ""
    fw = parse_stderr(err)
    rt = (stats or {}).get("runtime", {}) if isinstance(stats, dict) else {}
    ec = dict(rt.get("expert_cache", {}) or {})
    pr = dict(rt.get("predictor", {}) or {})
    gpu = rt.get("gpu", {}) or {}
    # Backfill legacy runtime blocks from the authoritative top-level
    # expert.cumulative block (pre-W9-01 binaries).
    expert_top = (stats or {}).get("expert", {}) if isinstance(stats, dict) else {}
    ecum = expert_top.get("cumulative", {}) if isinstance(expert_top, dict) else {}
    epred = expert_top.get("predictor", {}) if isinstance(expert_top, dict) else {}
    if ec.get("prediction_hits") is None and ecum.get("prediction_hits") is not None:
        ec["prediction_hits"] = ecum.get("prediction_hits")
    if ec.get("prediction_resident_rate") is None and ecum.get("prediction_resident_rate") is not None:
        ec["prediction_resident_rate"] = ecum.get("prediction_resident_rate")
    if ec.get("slots_per_layer") is None and expert_top.get("slots_per_layer") is not None:
        ec["slots_per_layer"] = expert_top.get("slots_per_layer")
    if pr.get("dropped") is None and epred.get("dropped") is not None:
        pr["dropped"] = epred.get("dropped")
    buckets, mem = pool_buckets(stats)
    cleanup = (stats or {}).get("cleanup", {}) if isinstance(stats, dict) else {}
    c_gpu = (cleanup or {}).get("gpu", {}) or {}
    c_mem = (cleanup or {}).get("memory", {}) or {}
    c_ec = (cleanup or {}).get("expert_cache", {}) or {}
    return {
        "label": run_dir.name,
        "rc": man.get("rc"),
        "env": man.get("env", {}),
        "wall_shell_ms": man.get("wall_shell_ms"),
        "vram_before_b": man.get("vram_before_b"),
        "vram_after_b": man.get("vram_after_b"),
        "vram_peak_sample_b": vram_peak(run_dir),
        **fw,
        "pool_total_b": mem.get("pool_total_bytes"),
        "mem_used_b": mem.get("used_bytes"),
        "mem_peak_b": mem.get("peak_bytes"),
        "live_leases": mem.get("live_leases"),
        "buckets": buckets,
        "ec": {k: ec.get(k) for k in [
            "demand_hits", "demand_loads", "prefetch_hits", "prefetch_loads",
            "prediction_hits", "prediction_resident_rate", "evictions",
            "evicted_next", "skipped", "prefetch_dropped", "prefetch_candidates",
            "prefetch_throttled", "throttled_prefill", "throttled_cap",
            "throttled_watermark", "h2d_bytes", "h2d_bytes_prefill",
            "h2d_bytes_decode", "prefill_plans", "decode_plans", "prefill_mode",
            "slots_per_layer", "num_layers", "total_slots", "layer_poll_calls",
            "poll_all_calls", "global_poll_calls", "global_poll_ns",
            "forward_boundaries", "poll_dedup_global", "device_bytes"]},
        "pr": {k: pr.get(k) for k in [
            "submitted", "consumed", "published", "hits", "compared", "dropped",
            "confidence_filtered", "prediction_hits", "prefetch_dropped",
            "prefetch_hits", "prefetch_loads", "thread_running"]},
        "gpu": {k: gpu.get(k) for k in ["host_syncs", "h2d_bytes", "events_live",
                                        "device_bytes_peak"]},
        "cleanup": {
            "gpu_events_live": c_gpu.get("events_live"),
            "mem_live_leases": c_mem.get("live_leases"),
            "mem_used_b": c_mem.get("used_bytes"),
            "ec_prefetch_loads": c_ec.get("prefetch_loads"),
        },
    }


def fmt_gib(x):
    return None if x is None else round(x / 1073741824, 3)


def to_md(rows):
    hdr = ("| label | slots | env | pre ms | dec ms | F5 ms | total ms | "
           "TPS(dec) | demand h/l | evict | predH | pfLoad | strictH | drop | thr | "
           "H2D GB | preH2D GB | decH2D GB | hostSync | pool GiB | compat used/cap MiB | "
           "ws used/cap MiB | VRAM peak GiB | events clean | leases clean | ids |")
    sep = "|" + "---|" * 26
    lines = [hdr, sep]
    for r in rows:
        dec = r.get("decode_ms_median")
        tps = round(1000.0 / dec, 3) if dec else None
        b = r.get("buckets", {})
        compat = b.get("compat", {})
        ws = b.get("workspace", {})
        ec = r.get("ec", {})
        env = ",".join(f"{k.replace('SI_W5_EXPERT_','').replace('SI_W5_PREDICT_','PRED_')}={v}"
                       for k, v in sorted(r.get("env", {}).items())) or "-"
        vals = [
            r["label"], ec.get("slots_per_layer"), env,
            r.get("prefill_ms_median"), dec, r.get("f5_ms"), r.get("total_ms"), tps,
            f"{ec.get('demand_hits')}/{ec.get('demand_loads')}", ec.get("evictions"),
            ec.get("prediction_hits"), ec.get("prefetch_loads"), ec.get("prefetch_hits"),
            ec.get("prefetch_dropped"), ec.get("prefetch_throttled"),
            round((ec.get("h2d_bytes") or 0) / 1e9, 3),
            round((ec.get("h2d_bytes_prefill") or 0) / 1e9, 3),
            round((ec.get("h2d_bytes_decode") or 0) / 1e9, 3),
            r.get("gpu", {}).get("host_syncs"),
            fmt_gib(r.get("pool_total_b")),
            f"{round((compat.get('used_b') or 0)/1048576,1)}/{round((compat.get('capacity_b') or 0)/1048576,1)}",
            f"{round((ws.get('used_b') or 0)/1048576,1)}/{round((ws.get('capacity_b') or 0)/1048576,1)}",
            fmt_gib(r.get("vram_peak_sample_b")),
            r.get("cleanup", {}).get("gpu_events_live"),
            r.get("cleanup", {}).get("mem_live_leases"),
            ",".join(map(str, r.get("generated_ids") or [])),
        ]
        lines.append("| " + " | ".join(str(v) for v in vals) + " |")
    return "\n".join(lines)


def main():
    args = sys.argv[1:]
    root = None
    labels = None
    md_out = None
    dirs = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--root":
            root = Path(args[i + 1]); i += 2
        elif a == "--labels":
            labels = args[i + 1].split(","); i += 2
        elif a == "--md":
            md_out = Path(args[i + 1]); i += 2
        else:
            dirs.append(Path(a)); i += 1
    if root:
        for d in sorted(root.iterdir()):
            if d.is_dir() and (labels is None or d.name in labels):
                dirs.append(d)
    rows = [summarize(d) for d in dirs if (d / "stats.json").exists() or (d / "stderr.log").exists()]
    print(json.dumps(rows, indent=1, ensure_ascii=False))
    if md_out:
        md = to_md(rows) + "\n"
        md_out.write_text(md)
        print(f"\n[wrote] {md_out}", file=sys.stderr)
        print(md, file=sys.stderr)


if __name__ == "__main__":
    main()
