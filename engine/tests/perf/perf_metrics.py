#!/usr/bin/env python3
"""Shallow Infra W5/W6 GPU performance regression & profiling parser.

Consumes one engine run directory produced by run_perf.sh:
    <run_dir>/stdout.log, stderr.log, stats.json, manifest.json
or a run root containing many run_* directories (aggregation mode),
or a legacy W6 audit directory (qwen_gpu_stats.json + qwen_gpu.err).

Outputs a machine-readable metrics JSON and a Markdown report.  With
--check REF.json it compares canonical-group medians against a reference
metrics file and exits non-zero on hard regressions.

Stdlib only; designed for repeatable MI50 (gfx906) runs under flock.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

FORWARD_RE = re.compile(
    r"\[engine\] token=(\d+) pos=(\d+) forward_ms=([0-9.]+) "
    r"gpu_calls=(\d+) cpu_calls=(\d+)"
)
TOTAL_RE = re.compile(r"\[engine\] total ([0-9.]+) ms")
GENIDS_RE = re.compile(r"\[engine\] generated ids:\s*(.*)")
POOL_RE = re.compile(r"\[w5-runtime\]\s+pool\s+(\S+)\s+bytes=(\d+)")
MTPS_RE = re.compile(r"\[mtp\] stats\s+(\{.*\})")
MTPIDS_RE = re.compile(r"\[mtp\] ids:\s*(.*)")

# Capacity-aware gate defaults (a7c2f36 / 857d691 102-slot config on MI50).
CAPACITY_DEFAULTS = {
    "vram_peak_limit_gib": 14.0,   # physical rocm-smi 1Hz peak ceiling
    "events_slope_abs_per_token": 0.1,  # cleanup events_live slope vs generated N
    "events_range_tol": 2,        # absolute spread across the N series
    "high_n_slope_per_token": 2.0,     # WARN threshold for late occupancy growth
    "project_n": 64,               # late-slope linear projection horizon
    "nonexpert_lease_per_pool": 8, # structural allowance for non-expert pools
    "nonexpert_lease_fixed": 512, # static_weights (413 leases) + scratch headroom
    "decode_regress_tol": 0.10,
    "host_syncs_regress_tol": 0.05,
    "h2d_regress_tol": 0.05,
    "d2h_regress_tol": 0.05,
    "demand_loads_regress_tol": 0.15,
    "evictions_regress_tol": 0.20,
    "vram_delta_after_suite_mib": 256,
}


def _num(d, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur or cur[k] is None:
            return default
        cur = cur[k]
    return cur


def _median(xs):
    return statistics.median(xs) if xs else None


def _p95(xs):
    if not xs:
        return None
    xs = sorted(xs)
    idx = max(0, math.ceil(0.95 * len(xs)) - 1)
    return xs[idx]


def _stdev(xs):
    return statistics.stdev(xs) if len(xs) >= 2 else 0.0


def _mb(x):
    return None if x is None else x / (1024 * 1024)


def _gib(x):
    return None if x is None else x / (1024 ** 3)


def load_json_lenient(path: Path):
    text = path.read_text(errors="replace")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Engine appends a cleanup object via string surgery; if that ever
        # produces malformed JSON, salvage the prefix up to the last top-level
        # close brace before the appended fragment.
        cut = text.rfind(',"cleanup"')
        if cut > 0:
            try:
                return json.loads(text[:cut] + "}")
            except json.JSONDecodeError:
                pass
        return None


def parse_stderr(text: str):
    forwards = []
    total_ms = None
    generated_ids = None
    pools = {}
    mtp = []
    mtp_ids = None
    for line in text.splitlines():
        m = FORWARD_RE.search(line)
        if m:
            forwards.append({
                "token": int(m.group(1)),
                "pos": int(m.group(2)),
                "forward_ms": float(m.group(3)),
                "gpu_calls": int(m.group(4)),
                "cpu_calls": int(m.group(5)),
            })
            continue
        m = TOTAL_RE.search(line)
        if m:
            total_ms = float(m.group(1))
        m = GENIDS_RE.search(line)
        if m:
            ids = m.group(1).split()
            generated_ids = [int(x) for x in ids if x.lstrip("-").isdigit()]
        m = MTPIDS_RE.search(line)
        if m:
            ids = m.group(1).split()
            mtp_ids = [int(x) for x in ids if x.lstrip("-").isdigit()]
        m = POOL_RE.search(line)
        if m:
            pools[m.group(1)] = int(m.group(2))
        m = MTPS_RE.search(line)
        if m:
            try:
                mtp.append(json.loads(m.group(1)))
            except json.JSONDecodeError:
                pass
    return {
        "forwards": forwards,
        "total_wall_ms": total_ms,
        "generated_ids": generated_ids,
        "mtp_ids": mtp_ids,
        "pools_logged": pools,
        "mtp_stats": mtp,
    }


def extract_stats(stats: dict | None):
    if not isinstance(stats, dict):
        return {}
    rt = stats.get("runtime", {}) if isinstance(stats.get("runtime"), dict) else {}
    cleanup = stats.get("cleanup", {}) if isinstance(stats.get("cleanup"), dict) else {}
    gpu = rt.get("gpu", {}) or {}
    gpu_clean = cleanup.get("gpu", {}) or {}
    mem = rt.get("memory", {}) or {}
    mem_clean = cleanup.get("memory", {}) or {}
    pred = rt.get("predictor", {}) or {}
    pred_clean = cleanup.get("predictor", {}) or {}
    ec = rt.get("expert_cache", {}) or {}
    ec_clean = cleanup.get("expert_cache", {}) or {}
    chain = stats.get("gpu_chain", {}) or {}
    qsa = stats.get("qsa", {}) or {}
    mtp = stats.get("mtp", {}) if isinstance(stats.get("mtp"), dict) else {}
    page_cache = rt.get("page_cache", {}) if isinstance(rt.get("page_cache"), dict) else {}
    pools_stats = mem.get("pools", []) or []
    pools_cleanup = mem_clean.get("pools", []) or []
    # 857d691+ emits the authoritative rich expert block at top-level "expert"
    # (qwen4_stats.cpp): cumulative.prediction_hits / prediction_resident_rate
    # and expert.predictor.dropped live there; runtime.expert_cache is a flat
    # mirror that still lacks prediction_hits. Backfill the flat dicts so the
    # rest of the parser sees one uniform schema.
    expert_top = stats.get("expert", {}) if isinstance(stats.get("expert"), dict) else {}
    expert_cum = expert_top.get("cumulative", {}) if isinstance(expert_top.get("cumulative"), dict) else {}
    expert_pred = expert_top.get("predictor", {}) if isinstance(expert_top.get("predictor"), dict) else {}
    if not ec.get("prediction_hits") and expert_cum.get("prediction_hits") is not None:
        ec["prediction_hits"] = expert_cum.get("prediction_hits")
    if not ec.get("prediction_resident_rate") and expert_cum.get("prediction_resident_rate") is not None:
        ec["prediction_resident_rate"] = expert_cum.get("prediction_resident_rate")
    if not ec.get("slots_per_layer") and expert_top.get("slots_per_layer") is not None:
        ec["slots_per_layer"] = expert_top.get("slots_per_layer")
    if not pred.get("dropped") and expert_pred.get("dropped") is not None:
        pred["dropped"] = expert_pred.get("dropped")

    def pick(*pairs):
        out = {}
        for k, v in pairs:
            if v is not None:
                out[k] = v
        return out

    pools = mem.get("pools", []) or []
    pool_buckets = {}
    for p in pools:
        name = p.get("name", "")
        if name.startswith("w4_expert_"):
            bucket = "expert"
        elif name.startswith("w4_kv_"):
            bucket = "kv"
        elif name.startswith("w4_gdn_"):
            bucket = "gdn"
        elif name.startswith("w4_indexer_"):
            bucket = "indexer"
        elif name == "w5_compat_scratch":
            bucket = "compat_scratch"
        elif name == "static_weights":
            bucket = "static_weights"
        elif "control" in name:
            bucket = "control"
        elif "workspace" in name:
            bucket = "workspace"
        elif "staging" in name:
            bucket = "upload_staging"
        elif "tentative" in name:
            bucket = "tentative"
        elif name.startswith("w4_mtp"):
            bucket = "mtp"
        elif name.startswith("w4_ple"):
            bucket = "ple"
        else:
            bucket = "other"
        b = pool_buckets.setdefault(bucket, {"pools": 0, "capacity_bytes": 0, "live_leases": 0})
        b["pools"] += 1
        b["capacity_bytes"] += int(p.get("capacity_bytes", 0))
        b["live_leases"] += int(p.get("live_leases", 0))

    return {
        "gpu": pick(
            ("host_syncs", gpu.get("host_syncs")),
            ("h2d_bytes", gpu.get("h2d_bytes")),
            ("d2h_bytes", gpu.get("d2h_bytes")),
            ("h2d_calls", gpu.get("h2d_calls")),
            ("d2h_calls", gpu.get("d2h_calls")),
            ("copy_ops", gpu.get("copy_ops")),
            ("compute_ops", gpu.get("compute_ops")),
            ("events_live", gpu.get("events_live")),
            ("device_bytes_live", gpu.get("device_bytes_live")),
            ("device_bytes_peak", gpu.get("device_bytes_peak")),
            ("alloc_calls", gpu.get("alloc_calls")),
            ("free_calls", gpu.get("free_calls")),
            ("lease_count", gpu.get("lease_count")),
            ("upload_count", gpu.get("upload_count")),
        ),
        "gpu_cleanup": pick(
            ("host_syncs", gpu_clean.get("host_syncs")),
            ("h2d_bytes", gpu_clean.get("h2d_bytes")),
            ("d2h_bytes", gpu_clean.get("d2h_bytes")),
            ("events_live", gpu_clean.get("events_live")),
            ("device_bytes_live", gpu_clean.get("device_bytes_live")),
        ),
        "memory": pick(
            ("usable_bytes", mem.get("usable_bytes")),
            ("reserve_bytes", mem.get("reserve_bytes")),
            ("pool_total_bytes", mem.get("pool_total_bytes")),
            ("used_bytes", mem.get("used_bytes")),
            ("peak_bytes", mem.get("peak_bytes")),
            ("live_leases", mem.get("live_leases")),
            ("retired_leases", mem.get("retired_leases")),
            ("alloc_calls", mem.get("alloc_calls")),
            ("release_calls", mem.get("release_calls")),
            ("reap_calls", mem.get("reap_calls")),
        ),
        "memory_cleanup": pick(
            ("live_leases", mem_clean.get("live_leases")),
            ("retired_leases", mem_clean.get("retired_leases")),
            ("used_bytes", mem_clean.get("used_bytes")),
            ("pool_total_bytes", mem_clean.get("pool_total_bytes")),
        ),
        "pool_buckets": pool_buckets,
        "predictor": pick(
            ("submitted", pred.get("submitted")),
            ("consumed", pred.get("consumed")),
            ("published", pred.get("published")),
            ("hits", pred.get("hits")),
            ("compared", pred.get("compared")),
            ("dropped", pred.get("dropped")),
            ("thread_running", pred.get("thread_running")),
            ("ring_capacity", pred.get("ring_capacity")),
            ("latency_max_us", pred.get("latency_max_us")),
            ("latency_sum_us", pred.get("latency_sum_us")),
        ),
        "predictor_cleanup": pick(
            ("submitted", pred_clean.get("submitted")),
            ("consumed", pred_clean.get("consumed")),
            ("hits", pred_clean.get("hits")),
            ("compared", pred_clean.get("compared")),
            ("thread_running", pred_clean.get("thread_running")),
        ),
        "expert_cache": pick(
            ("demand_hits", ec.get("demand_hits")),
            ("demand_loads", ec.get("demand_loads")),
            ("prefetch_hits", ec.get("prefetch_hits")),
            ("prefetch_loads", ec.get("prefetch_loads")),
            ("prediction_hits", ec.get("prediction_hits")),
            ("prediction_resident_rate", ec.get("prediction_resident_rate")),
            ("evictions", ec.get("evictions")),
            ("evicted_next", ec.get("evicted_next")),
            ("skipped", ec.get("skipped")),
            ("prefetch_dropped", ec.get("prefetch_dropped")),
            ("h2d_bytes", ec.get("h2d_bytes")),
            ("slot_map_uploads", ec.get("slot_map_uploads")),
            ("assignment_uploads", ec.get("assignment_uploads")),
            ("device_bytes", ec.get("device_bytes")),
            ("slots_per_layer", ec.get("slots_per_layer")),
            ("resident_experts", ec.get("resident_experts")),
        ),
        "expert_cache_cleanup": pick(
            ("demand_hits", ec_clean.get("demand_hits")),
            ("demand_loads", ec_clean.get("demand_loads")),
            ("prefetch_hits", ec_clean.get("prefetch_hits")),
            ("prefetch_loads", ec_clean.get("prefetch_loads")),
            ("evictions", ec_clean.get("evictions")),
            ("h2d_bytes", ec_clean.get("h2d_bytes")),
            ("device_bytes", ec_clean.get("device_bytes")),
        ),
        "gpu_chain": chain if isinstance(chain, dict) else {},
        "qsa": qsa if isinstance(qsa, dict) else {},
        "expert_cumulative": expert_cum if isinstance(expert_cum, dict) else {},
        "expert_top_predictor": expert_pred if isinstance(expert_pred, dict) else {},
        "prefetch_semantics": expert_top.get("prefetch_semantics"),
        "cleanup_present": bool(cleanup),
        "mtp": pick(
            ("enabled", mtp.get("enabled")),
            ("D", mtp.get("D")),
            ("rounds", mtp.get("rounds")),
            ("drafts_proposed", mtp.get("drafts_proposed")),
            ("drafts_accepted", mtp.get("drafts_accepted")),
            ("acceptance_rate", mtp.get("acceptance_rate")),
            ("mtp_forwards", mtp.get("mtp_forwards")),
            ("target_forwards", mtp.get("target_forwards")),
            ("seed_forwards", mtp.get("seed_forwards")),
            ("mtp_ms", mtp.get("mtp_ms")),
            ("target_ms", mtp.get("target_ms")),
            ("total_ms", mtp.get("total_ms")),
            ("wall_ms", mtp.get("wall_ms")),
            ("final_pos", mtp.get("final_pos")),
            ("ids", mtp.get("ids")),
        ),
        "page_cache": pick(
            ("cow_pages", page_cache.get("cow_pages")),
            ("tentative_begins", page_cache.get("tentative_begins")),
            ("tentative_rollbacks", page_cache.get("tentative_rollbacks")),
            ("h2d_bytes", page_cache.get("h2d_bytes")),
            ("d2h_bytes", page_cache.get("d2h_bytes")),
            ("truncations", page_cache.get("truncations")),
        ),
        "pools_stats": pools_stats,
        "pools_cleanup": pools_cleanup,
    }


def build_run(run_dir: Path, legacy=False, prompt_n=None, max_tokens=None,
              label=None, manifest=None):
    run_dir = Path(run_dir)
    if legacy:
        stats_path = run_dir / "qwen_gpu_stats.json"
        err_path = run_dir / "qwen_gpu.err"
        out_path = run_dir / "qwen_gpu.out"
        stdout_text = out_path.read_text(errors="replace") if out_path.exists() else ""
        stderr_text = err_path.read_text(errors="replace") if err_path.exists() else ""
        man = {}
    else:
        stats_path = run_dir / "stats.json"
        err_path = run_dir / "stderr.log"
        out_path = run_dir / "stdout.log"
        stdout_text = out_path.read_text(errors="replace") if out_path.exists() else ""
        stderr_text = err_path.read_text(errors="replace") if err_path.exists() else ""
        man_path = run_dir / "manifest.json"
        man = json.loads(man_path.read_text()) if man_path.exists() else {}

    stats = load_json_lenient(stats_path) if stats_path.exists() else None
    parsed = parse_stderr(stderr_text)
    ex = extract_stats(stats)

    if prompt_n is None:
        prompt_n = man.get("prompt_n")
    if max_tokens is None:
        max_tokens = man.get("max_tokens")

    fws = parsed["forwards"]
    pre = [f["forward_ms"] for f in fws if prompt_n is not None and f["pos"] < prompt_n]
    dec = [f["forward_ms"] for f in fws if prompt_n is not None and f["pos"] >= prompt_n]
    # Fallback: if prompt_n unknown, treat first forward as prefill.
    if not pre and not dec and fws:
        pre = [fws[0]["forward_ms"]]
        dec = [f["forward_ms"] for f in fws[1:]]
        if prompt_n is None:
            prompt_n = 1

    n_fwd = len(fws)
    n_dec_fwd = len(dec)
    gen_ids = parsed["generated_ids"]
    if gen_ids is None and man.get("generated_ids"):
        gen_ids = man["generated_ids"]

    # MTP mode: authoritative block lives in stats.json ("mtp"), with a stderr
    # [mtp] stats fallback (printed before cleanup is appended to the file).
    mtp = dict(ex.get("mtp") or {})
    if not mtp and parsed.get("mtp_stats"):
        mtp = dict(parsed["mtp_stats"][-1].get("mtp", {}) or {})
    if gen_ids is None:
        if mtp.get("ids"):
            gen_ids = list(mtp["ids"])
        elif parsed.get("mtp_ids"):
            gen_ids = parsed["mtp_ids"]
    mtp_wall = mtp.get("wall_ms")
    mtp_ids_n = len(mtp.get("ids") or gen_ids or [])
    if mtp_wall and mtp_ids_n:
        mtp["gen_tokens_per_s"] = mtp_ids_n * 1000.0 / mtp_wall
        mtp["wall_ms_per_generated_token"] = mtp_wall / mtp_ids_n
    else:
        mtp["gen_tokens_per_s"] = None
        mtp["wall_ms_per_generated_token"] = None

    gpu = ex.get("gpu", {})
    ec = ex.get("expert_cache", {})
    pred = ex.get("predictor", {})
    mem = ex.get("memory", {})

    def per_fwd(v):
        return (v / n_fwd) if isinstance(v, (int, float)) and n_fwd else None

    # Expert hit rates.
    rates = {}
    dh, dl = ec.get("demand_hits"), ec.get("demand_loads")
    ph, pl = ec.get("prefetch_hits"), ec.get("prefetch_loads")
    pred_h = ec.get("prediction_hits")
    dropped = ec.get("prefetch_dropped")
    if isinstance(dh, (int, float)) and isinstance(dl, (int, float)) and dh + dl > 0:
        rates["demand_hit_rate"] = dh / (dh + dl)
        rates["demand_miss_rate"] = dl / (dh + dl)
    if isinstance(pred_h, (int, float)):
        # strict-lifecycle-v2 schema (857d691+): prefetch_hits is the one-shot
        # demand yield of real prefetch loads, so the yield is hits/loads;
        # prediction_hits is the planning-time residency overlap and joins
        # loads+dropped in the candidate funnel.
        rates["prefetch_rate_semantics"] = "strict-lifecycle-v2"
        rates["prefetch_yield_strict"] = (ph / pl) if isinstance(pl, (int, float)) and pl > 0 else 0.0
        rates["prefetch_hit_rate"] = rates["prefetch_yield_strict"]
        funnel = pred_h + (pl or 0) + (dropped or 0)
        rates["planning_funnel"] = funnel
        rates["prediction_resident_rate"] = (pred_h / funnel) if funnel > 0 else None
    elif isinstance(ph, (int, float)) and isinstance(pl, (int, float)) and ph + pl > 0:
        # Legacy schema (<857d691): prefetch_hits was the overlap metric and
        # the reported rate used hits/(hits+loads); kept for historical suites.
        rates["prefetch_rate_semantics"] = "legacy-overlap"
        rates["prefetch_hit_rate"] = ph / (ph + pl)
    if isinstance(pred.get("compared"), (int, float)) and pred["compared"] > 0:
        rates["predictor_feedback_hit_rate"] = pred.get("hits", 0) / pred["compared"]
    else:
        rates["predictor_feedback_hit_rate"] = None  # feedback not wired / no samples

    # CPU router matvecs per forward (W5 duplicate-router signature).
    cpu_calls = [f["cpu_calls"] for f in fws]
    gpu_calls = [f["gpu_calls"] for f in fws]

    overhead = None
    if parsed["total_wall_ms"] is not None and fws:
        overhead = parsed["total_wall_ms"] - sum(f["forward_ms"] for f in fws)

    run = {
        "schema": "shallow-infra-perf-run/v1",
        "run_id": run_dir.name,
        "label": label or man.get("label") or run_dir.name,
        "legacy": legacy,
        "timestamp": man.get("timestamp"),
        "git_commit": man.get("git_commit"),
        "git_dirty": man.get("git_dirty"),
        "binary": man.get("binary"),
        "model_dir": man.get("model_dir"),
        "spec": man.get("spec"),
        "command": man.get("command"),
        "env": man.get("env", {}),
        "exit_code": man.get("exit_code"),
        "prompt_n": prompt_n,
        "max_tokens": max_tokens,
        "mode": man.get("mode"),
        "wall_total_ms": parsed["total_wall_ms"],
        "non_forward_overhead_ms": overhead,
        "forwards": {
            "n": n_fwd,
            "prefill_n": len(pre),
            "decode_n": n_dec_fwd,
            "prefill_ms": pre,
            "decode_ms": dec,
            "prefill_ms_median": _median(pre),
            "prefill_ms_mean": statistics.mean(pre) if pre else None,
            "decode_ms_median": _median(dec),
            "decode_ms_mean": statistics.mean(dec) if dec else None,
            "decode_ms_p95": _p95(dec),
            "decode_ms_min": min(dec) if dec else None,
            "decode_ms_max": max(dec) if dec else None,
            "decode_tps_median": (1000.0 / _median(dec)) if _median(dec) else None,
            "prefill_tps_median": (prompt_n * 1000.0 / sum(pre)) if pre and prompt_n else None,
        },
        "cpu_calls_per_forward_median": _median(cpu_calls),
        "gpu_calls_legacy_per_forward_median": _median(gpu_calls),
        "generated_ids": gen_ids,
        "stdout_sha256": hashlib.sha256(stdout_text.encode()).hexdigest()[:16],
        "stdout_text": stdout_text.strip()[-500:],
        "gpu": gpu,
        "gpu_cleanup": ex.get("gpu_cleanup", {}),
        "memory": mem,
        "memory_cleanup": ex.get("memory_cleanup", {}),
        "pool_buckets": ex.get("pool_buckets", {}),
        "predictor": pred,
        "predictor_cleanup": ex.get("predictor_cleanup", {}),
        "expert_cache": ec,
        "expert_cache_cleanup": ex.get("expert_cache_cleanup", {}),
        "expert_cumulative": ex.get("expert_cumulative", {}),
        "expert_rates": rates,
        "gpu_chain": ex.get("gpu_chain", {}),
        "qsa": ex.get("qsa", {}),
        "cleanup_present": ex.get("cleanup_present", False),
        "mtp": mtp,
        "page_cache": ex.get("page_cache", {}),
        "pools_stats": ex.get("pools_stats", []),
        "pools_cleanup": ex.get("pools_cleanup", []),
        "per_forward": {
            "host_syncs": per_fwd(gpu.get("host_syncs")),
            "h2d_bytes": per_fwd(gpu.get("h2d_bytes")),
            "d2h_bytes": per_fwd(gpu.get("d2h_bytes")),
            "copy_ops": per_fwd(gpu.get("copy_ops")),
            "compute_ops": per_fwd(gpu.get("compute_ops")),
            "expert_demand_loads": per_fwd(ec.get("demand_loads")),
            "expert_evictions": per_fwd(ec.get("evictions")),
            "expert_h2d_bytes": per_fwd(ec.get("h2d_bytes")),
        },
        "vram_before_bytes": man.get("vram_before_bytes"),
        "vram_after_bytes": man.get("vram_after_bytes"),
        "residual_pids": man.get("residual_pids", []),
        "log_files": {
            "stderr": str(err_path),
            "stdout": str(out_path),
            "stats": str(stats_path),
        },
    }
    return run


def normalize_group(label: str) -> str:
    # run_perf.sh names per-rep dirs canonical_t16_r1..rN but they belong to
    # one canonical_t16 group; sweep/once labels are already group names.
    return re.sub(r"_r\d+$", "", label or "unknown")


def aggregate(runs):
    groups = {}
    for r in runs:
        r["group"] = normalize_group(r.get("label"))
        groups.setdefault(r["group"], []).append(r)

    def med_of(rs, path):
        vals = []
        for r in rs:
            cur = r
            for k in path:
                if not isinstance(cur, dict) or cur.get(k) is None:
                    cur = None
                    break
                cur = cur[k]
            if isinstance(cur, (int, float)):
                vals.append(cur)
        return _median(vals) if vals else None

    out_groups = {}
    for label, rs in sorted(groups.items()):
        dec_all = []
        pre_all = []
        for r in rs:
            dec_all.extend(r["forwards"]["decode_ms"])
            pre_all.extend(r["forwards"]["prefill_ms"])
        scalar_paths = {
            "wall_total_ms": ("wall_total_ms",),
            "non_forward_overhead_ms": ("non_forward_overhead_ms",),
            "forwards_n": ("forwards", "n"),
            "decode_ms_median": ("forwards", "decode_ms_median"),
            "decode_ms_mean": ("forwards", "decode_ms_mean"),
            "decode_ms_p95": ("forwards", "decode_ms_p95"),
            "decode_tps_median": ("forwards", "decode_tps_median"),
            "prefill_ms_median": ("forwards", "prefill_ms_median"),
            "prefill_tps_median": ("forwards", "prefill_tps_median"),
            "host_syncs": ("gpu", "host_syncs"),
            "h2d_bytes": ("gpu", "h2d_bytes"),
            "d2h_bytes": ("gpu", "d2h_bytes"),
            "copy_ops": ("gpu", "copy_ops"),
            "compute_ops": ("gpu", "compute_ops"),
            "events_live_stats": ("gpu", "events_live"),
            "events_live_cleanup": ("gpu_cleanup", "events_live"),
            "device_bytes_peak": ("gpu", "device_bytes_peak"),
            "memory_peak_bytes": ("memory", "peak_bytes"),
            "pool_total_bytes": ("memory", "pool_total_bytes"),
            "live_leases_stats": ("memory", "live_leases"),
            "live_leases_cleanup": ("memory_cleanup", "live_leases"),
            "memory_used_stats": ("memory", "used_bytes"),
            "memory_used_cleanup": ("memory_cleanup", "used_bytes"),
            "retired_leases_cleanup": ("memory_cleanup", "retired_leases"),
            "mtp_D": ("mtp", "D"),
            "mtp_rounds": ("mtp", "rounds"),
            "mtp_proposed": ("mtp", "drafts_proposed"),
            "mtp_accepted": ("mtp", "drafts_accepted"),
            "mtp_acceptance_rate": ("mtp", "acceptance_rate"),
            "mtp_mtp_ms": ("mtp", "mtp_ms"),
            "mtp_target_ms": ("mtp", "target_ms"),
            "mtp_wall_ms": ("mtp", "wall_ms"),
            "mtp_gen_tokens": ("mtp", "gen_tokens_per_s"),
            "mtp_wall_per_token_ms": ("mtp", "wall_ms_per_generated_token"),
            "mtp_cow_pages": ("page_cache", "cow_pages"),
            "mtp_tentative_begins": ("page_cache", "tentative_begins"),
            "mtp_tentative_rollbacks": ("page_cache", "tentative_rollbacks"),
            "expert_demand_hits": ("expert_cache", "demand_hits"),
            "expert_demand_loads": ("expert_cache", "demand_loads"),
            "expert_prefetch_hits": ("expert_cache", "prefetch_hits"),
            "expert_prefetch_loads": ("expert_cache", "prefetch_loads"),
            "expert_prediction_hits": ("expert_cache", "prediction_hits"),
            "expert_prefetch_dropped": ("expert_cache", "prefetch_dropped"),
            "expert_slots_per_layer": ("expert_cache", "slots_per_layer"),
            "expert_prefetch_yield": ("expert_rates", "prefetch_yield_strict"),
            "prediction_resident_rate": ("expert_rates", "prediction_resident_rate"),
            "planning_funnel": ("expert_rates", "planning_funnel"),
            "expert_evictions": ("expert_cache", "evictions"),
            "expert_h2d_bytes": ("expert_cache", "h2d_bytes"),
            "expert_device_bytes": ("expert_cache", "device_bytes"),
            "predictor_submitted": ("predictor", "submitted"),
            "predictor_consumed": ("predictor", "consumed"),
            "predictor_hits": ("predictor", "hits"),
            "predictor_compared": ("predictor", "compared"),
            "qsa_queries": ("qsa", "queries"),
            "cpu_calls_per_forward": ("cpu_calls_per_forward_median",),
            "host_syncs_per_forward": ("per_forward", "host_syncs"),
            "h2d_bytes_per_forward": ("per_forward", "h2d_bytes"),
            "d2h_bytes_per_forward": ("per_forward", "d2h_bytes"),
            "expert_demand_loads_per_forward": ("per_forward", "expert_demand_loads"),
            "expert_evictions_per_forward": ("per_forward", "expert_evictions"),
            "expert_h2d_bytes_per_forward": ("per_forward", "expert_h2d_bytes"),
        }
        med = {k: med_of(rs, p) for k, p in scalar_paths.items()}
        # Rates from median counters.
        dh, dl = med.get("expert_demand_hits"), med.get("expert_demand_loads")
        ph, pl = med.get("expert_prefetch_hits"), med.get("expert_prefetch_loads")
        pred_h = med.get("expert_prediction_hits")
        med["demand_hit_rate"] = (dh / (dh + dl)) if dh is not None and dl is not None and dh + dl else None
        if pred_h is not None:
            med["prefetch_rate_semantics"] = "strict-lifecycle-v2"
            med["prefetch_hit_rate"] = (ph / pl) if ph is not None and pl else 0.0
            dropped = med.get("expert_prefetch_dropped")
            funnel = (pred_h or 0) + (pl or 0) + (dropped or 0)
            med["planning_funnel"] = funnel
            med["prediction_resident_rate"] = (pred_h / funnel) if funnel else None
        else:
            med["prefetch_rate_semantics"] = "legacy-overlap"
            med["prefetch_hit_rate"] = (ph / (ph + pl)) if ph is not None and pl is not None and ph + pl else None
        med["predictor_feedback_hit_rate"] = None
        if med.get("predictor_compared"):
            med["predictor_feedback_hit_rate"] = (med.get("predictor_hits") or 0) / med["predictor_compared"]
        med["decode_ms_pooled_median"] = _median(dec_all)
        med["decode_tps_pooled"] = (1000.0 / _median(dec_all)) if dec_all else None
        med["n_reps"] = len(rs)
        med["generated_ids_consistent"] = len({
            json.dumps(r.get("generated_ids")) for r in rs
            if r.get("generated_ids") is not None
        }) <= 1
        med["stdout_hashes"] = sorted({r.get("stdout_sha256") for r in rs if r.get("stdout_sha256")})
        out_groups[label] = {"median": med, "runs": rs}

    # Capacity sweep series: cap_n<N> single-rep groups ordered by token count.
    cap_series = []
    for label, g in out_groups.items():
        mm = re.fullmatch(r"cap_n(\d+)", label)
        if not mm:
            continue
        m = g["median"]
        cap_series.append({
            "n": int(mm.group(1)), "group": label,
            "events_live_cleanup": m.get("events_live_cleanup"),
            "events_live_stats": m.get("events_live_stats"),
            "live_leases_cleanup": m.get("live_leases_cleanup"),
            "live_leases_stats": m.get("live_leases_stats"),
            "memory_used_cleanup": m.get("memory_used_cleanup"),
            "memory_used_stats": m.get("memory_used_stats"),
            "host_syncs": m.get("host_syncs"),
            "h2d_bytes": m.get("h2d_bytes"),
            "d2h_bytes": m.get("d2h_bytes"),
            "expert_evictions": m.get("expert_evictions"),
            "expert_demand_loads": m.get("expert_demand_loads"),
            "cow_pages": m.get("mtp_cow_pages"),
            "tentative_rollbacks": m.get("mtp_tentative_rollbacks"),
        })
    cap_series.sort(key=lambda x: x["n"])

    # MTP D-sweep groups: mtp_d<D>_t16 singles and mtp_d<D>_canonical_t16 reps.
    mtp_groups = {}
    for label, g in out_groups.items():
        mm = re.fullmatch(r"mtp_d(\d+)(?:_(?:canonical_)?t16)?", label)
        if not mm:
            continue
        d = int(mm.group(1))
        mtp_groups.setdefault(d, []).append(label)

    return {"schema": "shallow-infra-perf-aggregate/v1", "groups": out_groups,
            "capacity_series": cap_series, "mtp_groups": mtp_groups,
            "generated_at": datetime.now(timezone.utc).astimezone().isoformat()}


def fmt_bytes(x):
    if x is None:
        return "n/a"
    if x >= 2 ** 30:
        return f"{x / 2 ** 30:.3f} GiB"
    if x >= 2 ** 20:
        return f"{x / 2 ** 20:.1f} MiB"
    if x >= 2 ** 10:
        return f"{x / 2 ** 10:.1f} KiB"
    return f"{x:.0f} B"


def fmt_ms(x):
    return "n/a" if x is None else f"{x:.1f}"


def fmt_pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def render_markdown(agg, ref=None, check=None, meta=None, cap_check=None):
    lines = []
    lines.append("# Shallow Infra W5/W6 GPU 性能剖析报告（perf_metrics.py 生成）")
    lines.append("")
    if meta:
        for k, v in meta.items():
            lines.append(f"- **{k}**: {v}")
    lines.append(f"- 生成时间: {agg['generated_at']}")
    lines.append("")

    canon = agg["groups"].get("canonical_t16") or agg["groups"].get("canonical")
    if canon:
        m = canon["median"]
        lines.append("## 1. 摘要（canonical 16-token，多轮中位数）")
        lines.append("")
        lines.append("| 指标 | 值 |")
        lines.append("|---|---:|")
        rows = [
            ("decode 单 token 时延中位 (ms)", fmt_ms(m.get("decode_ms_median"))),
            ("decode TPS (1000/中位时延)", f"{m['decode_tps_median']:.3f}" if m.get("decode_tps_median") else "n/a"),
            ("decode p95 (ms)", fmt_ms(m.get("decode_ms_p95"))),
            ("prefill 中位 (ms/forward)", fmt_ms(m.get("prefill_ms_median"))),
            ("wall total (ms, 含加载)", fmt_ms(m.get("wall_total_ms"))),
            ("非 forward 开销 (ms, 加载/初始化)", fmt_ms(m.get("non_forward_overhead_ms") if "non_forward_overhead_ms" in m else None)),
            ("host_syncs 总计 / 每 forward", f"{m.get('host_syncs')} / {m.get('host_syncs_per_forward') and round(m['host_syncs_per_forward'],1)}"),
            ("H2D 字节 / 每 forward", f"{fmt_bytes(m.get('h2d_bytes'))} / {fmt_bytes(m.get('h2d_bytes_per_forward'))}"),
            ("D2H 字节 / 每 forward", f"{fmt_bytes(m.get('d2h_bytes'))} / {fmt_bytes(m.get('d2h_bytes_per_forward'))}"),
            ("copy_ops / compute_ops", f"{m.get('copy_ops')} / {m.get('compute_ops')}"),
            ("专家 demand 命中率", fmt_pct(m.get("demand_hit_rate"))),
            ("专家槽位/层 (slots_per_layer)", str(m.get("expert_slots_per_layer")) if m.get("expert_slots_per_layer") is not None else "n/a"),
            ("预取严格 yield (strict hits/loads)", fmt_pct(m.get("expert_prefetch_yield")) if m.get("prefetch_rate_semantics") == "strict-lifecycle-v2" else fmt_pct(m.get("prefetch_hit_rate"))),
            ("预测驻留率 prediction_hits/漏斗", fmt_pct(m.get("prediction_resident_rate")) if m.get("prediction_resident_rate") is not None else "n/a"),
            ("prediction_hits / prefetch_loads / dropped", f"{m.get('expert_prediction_hits')} / {m.get('expert_prefetch_loads')} / {m.get('expert_prefetch_dropped')}"),
            ("规划漏斗 (pred+load+drop)", str(m.get("planning_funnel")) if m.get("planning_funnel") is not None else "n/a"),
            ("专家 demand_loads / evictions", f"{m.get('expert_demand_loads')} / {m.get('expert_evictions')}"),
            ("专家 H2D 字节", fmt_bytes(m.get("expert_h2d_bytes"))),
            ("Predictor 反馈命中率", "未接线(compared=0)" if m.get("predictor_compared") in (0, None) else fmt_pct(m.get("predictor_feedback_hit_rate"))),
            ("events_live (stats / cleanup)", f"{m.get('events_live_stats')} / {m.get('events_live_cleanup')}"),
            ("live_leases (stats / cleanup)", f"{m.get('live_leases_stats')} / {m.get('live_leases_cleanup')}"),
            ("VRAM pool_total / peak", f"{fmt_bytes(m.get('pool_total_bytes'))} / {fmt_bytes(m.get('memory_peak_bytes'))}"),
            ("generated ids 跨轮一致", str(m.get("generated_ids_consistent"))),
        ]
        for k, v in rows:
            lines.append(f"| {k} | {v} |")
        lines.append("")
    else:
        lines.append("## 1. 摘要（canonical 16-token，多轮中位数）")
        lines.append("")
        lines.append("本套件无 `canonical_t16` 组（例如纯 `--mtp-sweep` 套件）；"
                     "请见 §2 分组明细与 §6 MTP D sweep。")
        lines.append("")

    lines.append("## 2. 分组明细（含 sweep / once）")
    lines.append("")
    lines.append("| group | reps | fwd/run | decode ms med/p95 | TPS | host_syncs/fwd | H2D/fwd | D2H/fwd | dem loads/fwd | evict/fwd | dem hit |")
    lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for label, g in sorted(agg["groups"].items()):
        m = g["median"]
        lines.append("| {label} | {n} | {nf} | {dm}/{p95} | {tps} | {hs} | {h2d} | {d2h} | {dl} | {ev} | {hr} |".format(
            label=label, n=m.get("n_reps"), nf=m.get("forwards_n"),
            dm=fmt_ms(m.get("decode_ms_median")), p95=fmt_ms(m.get("decode_ms_p95")),
            tps=f"{m['decode_tps_median']:.2f}" if m.get("decode_tps_median") else "n/a",
            hs=f"{m['host_syncs_per_forward']:.1f}" if m.get("host_syncs_per_forward") else "n/a",
            h2d=fmt_bytes(m.get("h2d_bytes_per_forward")),
            d2h=fmt_bytes(m.get("d2h_bytes_per_forward")),
            dl=f"{m['expert_demand_loads_per_forward']:.1f}" if m.get("expert_demand_loads_per_forward") else "n/a",
            ev=f"{m['expert_evictions_per_forward']:.1f}" if m.get("expert_evictions_per_forward") else "n/a",
            hr=fmt_pct(m.get("demand_hit_rate")),
        ))
    lines.append("")

    # Per-run table for canonical
    if canon:
        lines.append("## 3. canonical 每轮原始值")
        lines.append("")
        lines.append("| run | wall ms | fwd | dec med ms | host_syncs | H2D | D2H | dem loads | evict | events live | live leases cleanup | ids |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in canon["runs"]:
            lines.append("| {rid} | {wall} | {nf} | {dm} | {hs} | {h2d} | {d2h} | {dl} | {ev} | {evl} | {ll} | {ids} |".format(
                rid=r["run_id"], wall=fmt_ms(r.get("wall_total_ms")),
                nf=r["forwards"]["n"], dm=fmt_ms(r["forwards"]["decode_ms_median"]),
                hs=r["gpu"].get("host_syncs"), h2d=fmt_bytes(r["gpu"].get("h2d_bytes")),
                d2h=fmt_bytes(r["gpu"].get("d2h_bytes")),
                dl=r["expert_cache"].get("demand_loads"), ev=r["expert_cache"].get("evictions"),
                evl=r["gpu_cleanup"].get("events_live", r["gpu"].get("events_live")),
                ll=r["memory_cleanup"].get("live_leases", r["memory"].get("live_leases")),
                ids=" ".join(map(str, (r.get("generated_ids") or [])[:8])) + ("…" if len(r.get("generated_ids") or []) > 8 else ""),
            ))
        lines.append("")
    else:
        lines.append("## 3. canonical 每轮原始值")
        lines.append("")
        lines.append("本套件无 canonical 组。")
        lines.append("")

    # Pool buckets
    if canon and canon["runs"]:
        buckets = canon["runs"][0].get("pool_buckets", {})
        if buckets:
            lines.append("## 4. VRAM 池分桶（canonical 首轮，容量口径）")
            lines.append("")
            lines.append("| 桶 | 池数 | 容量 | 存活 lease |")
            lines.append("|---|---:|---:|---:|")
            for k, b in sorted(buckets.items(), key=lambda kv: -kv[1]["capacity_bytes"]):
                lines.append(f"| {k} | {b['pools']} | {fmt_bytes(b['capacity_bytes'])} | {b['live_leases']} |")
            lines.append("")
    else:
        lines.append("## 4. VRAM 池分桶（canonical 首轮，容量口径）")
        lines.append("")
        lines.append("本套件无 canonical 组，无池分桶。")
        lines.append("")

    # Regression
    if check:
        lines.append("## 5. 回归门（vs 参考基线，旧 w6 DEFAULT_THRESHOLDS）")
        lines.append("")
        lines.append("| 指标 | 参考 | 当前中位 | 变化 | 阈值 | 判定 |")
        lines.append("|---|---:|---:|---:|---:|:--:|")
        for row in check["rows"]:
            lines.append("| {name} | {ref} | {cur} | {delta} | {thr} | {verdict} |".format(**row))
        lines.append("")
        lines.append(f"**总体结论: {check['verdict']}**")
        lines.append("")
    else:
        lines.append("## 5. 回归门（vs 参考基线，旧 w6 DEFAULT_THRESHOLDS）")
        lines.append("")
        lines.append("本套件未传 `--check`，未运行旧 w6 门；旧门阈值保持冻结，见容量门 §7 与 `gate_old_w6.*`。")
        lines.append("")

    # MTP D-sweep section
    mtp_groups = agg.get("mtp_groups") or {}
    lines.append("## 6. MTP 投机解码 D sweep（--mtp D）")
    lines.append("")
    if mtp_groups:
        lines.append("| D | groups | rounds | proposed | accepted | rate | mtp_ms | target_ms | wall_ms | gen tok/s | COW pages/begins/rollbacks | events cleanup | ids 一致 |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|:--:|")
        for d in sorted(mtp_groups):
            for label in mtp_groups[d]:
                m = agg["groups"][label]["median"]
                ids_sets = {json.dumps(r.get("mtp", {}).get("ids") or r.get("generated_ids"))
                            for r in agg["groups"][label]["runs"]}
                ids_ok = "yes" if len(ids_sets) <= 1 else "**DIFF**"
                lines.append("| {d} | {lab} | {rnd} | {pr} | {ac} | {rate} | {mm} | {tm} | {w} | {tps} | {cow}/{beg}/{rb} | {ev} | {ids} |".format(
                    d=d, lab=label, rnd=m.get("mtp_rounds"), pr=m.get("mtp_proposed"),
                    ac=m.get("mtp_accepted"),
                    rate=fmt_pct(m.get("mtp_acceptance_rate")),
                    mm=fmt_ms(m.get("mtp_mtp_ms")), tm=fmt_ms(m.get("mtp_target_ms")),
                    w=fmt_ms(m.get("mtp_wall_ms")),
                    tps=f"{m['mtp_gen_tokens']:.2f}" if m.get("mtp_gen_tokens") else "n/a",
                    cow=m.get("mtp_cow_pages"), beg=m.get("mtp_tentative_begins"),
                    rb=m.get("mtp_tentative_rollbacks"),
                    ev=m.get("events_live_cleanup"), ids=ids_ok))
        lines.append("")
        lines.append("> 注：MTP `wall_ms` 仅覆盖 `generate_greedy_mtp`（不含模型加载）；"
                     "target_ms 为权威 trunk 校验/提交，mtp_ms 为 blk.40 draft 前向。"
                     "投机解码目标权威，正常情况下各 D 的生成 ids 应与非 MTP greedy 完全一致。")
        lines.append("")
    else:
        lines.append("本套件未运行 MTP（无 `--mtp` / `--mtp-sweep`）。")
        lines.append("")

    # Capacity-aware gate section
    if cap_check:
        lines.append("## 7. 容量感知门（capacity gate，102 槽容量口径）")
        lines.append("")
        lines.append(f"**总体结论: {cap_check['verdict']}**")
        lines.append("")
        lines.append("| 检查 | 当前 | 阈值/参考 | 判定 | 备注 |")
        lines.append("|---|---|---|:--:|---|")
        for row in cap_check["rows"]:
            lines.append("| {name} | {cur} | {threshold} | **{verdict}** | {detail} |".format(
                name=_mdcell(row.get("name", "")), cur=_mdcell(row.get("cur", "")),
                threshold=_mdcell(row.get("threshold", "")),
                verdict=_mdcell(row.get("verdict", "")), detail=_mdcell(row.get("detail", ""))))
        lines.append("")
        if cap_check.get("warnings"):
            lines.append("**WARN 项（不阻断，需人工确认）：**")
            for w in cap_check["warnings"]:
                lines.append(f"- {w}")
            lines.append("")
        series = cap_check.get("series") or []
        if series:
            lines.append("### 7.1 N sweep 斜率序列（cap_n1/n8/n20/n32/n36）")
            lines.append("")
            lines.append("| N | ev(c/s) | leases(c/s) | used cleanup | host_syncs | H2D B | evict | demand loads | COW/rollback |")
            lines.append("|---:|---|---|---:|---:|---:|---:|---:|---|")
            for p in series:
                lines.append("| {n} | {ec}/{es} | {lc}/{ls} | {uc} | {hs} | {h2d} | {ev} | {dl} | {cow}/{rb} |".format(
                    n=p["n"], ec=p.get("events_live_cleanup"), es=p.get("events_live_stats"),
                    lc=p.get("live_leases_cleanup"), ls=p.get("live_leases_stats"),
                    uc=fmt_bytes(p.get("memory_used_cleanup")),
                    hs=p.get("host_syncs"), h2d=fmt_bytes(p.get("h2d_bytes")),
                    ev=p.get("expert_evictions"), dl=p.get("expert_demand_loads"),
                    cow=p.get("cow_pages"), rb=p.get("tentative_rollbacks")))
            lines.append("")
        ceil = cap_check.get("ceiling")
        if ceil:
            lines.append(f"容量账：expert 池 {ceil['expert_pools']} × {ceil['slots_per_layer']} 槽 "
                         f"= {ceil['expert_pools']*ceil['slots_per_layer']} lease 硬顶；"
                         f"非 expert 池 {ceil['nonexpert_pools']} 个；"
                         f"结构总顶 {ceil['ceiling_leases']}；"
                         f"实测峰值 {ceil['max_cleanup_leases']}@n{ceil['max_at_n']}。")
            lines.append("")
    else:
        lines.append("## 7. 容量感知门（capacity gate，102 槽容量口径）")
        lines.append("")
        lines.append("本套件未传 `--capacity-check`（纯 MTP sweep 或旧套件）；"
                     "容量门结论见 `gate_capacity.{json,md}` 与 W10 报告。")
        lines.append("")

    lines.append("## 8. 复现")
    lines.append("")
    lines.append("```bash")
    lines.append("cd /home/wpp/si-wt/gpu-audit")
    lines.append("bash engine/tests/perf/run_perf.sh --full   # 旧 w6 套件（3 轮 + sweep + once），flock 串行")
    lines.append("bash engine/tests/perf/run_perf.sh --quick   # 快速单轮冒烟")
    lines.append("# 容量感知门套件：3 canonical + cap_n1/8/20/32/36 + once + n36 物理 VRAM 探针")
    lines.append("bash engine/tests/perf/run_perf.sh --capacity-gate \\")
    lines.append("  --check engine/tests/perf/baselines/04408ad_fresh_metrics.json \\")
    lines.append("  --capacity-check engine/tests/perf/baselines/a7c2f36_fresh_metrics.json")
    lines.append("# MTP D=1..4 sweep（可与容量门套件分两次持锁运行）")
    lines.append("bash engine/tests/perf/run_perf.sh --mtp-sweep 1,2,3,4")
    lines.append("```")
    lines.append("")
    lines.append("> 所有 GPU 运行经 `flock /home/wpp/si-wt/.gpu_test.lock` 串行；脚本只运行本 worktree 构建的二进制，不触碰其他 worktree。")
    return "\n".join(lines)


DEFAULT_THRESHOLDS = {
    # metric path in canonical median -> (rel tolerance, direction, label)
    "decode_ms_median": (0.15, "up", "decode 时延"),
    "host_syncs_per_forward": (0.10, "up", "每 forward host_syncs"),
    "h2d_bytes_per_forward": (0.10, "up", "每 forward H2D 字节"),
    "d2h_bytes_per_forward": (0.10, "up", "每 forward D2H 字节"),
    "expert_demand_loads_per_forward": (0.15, "up", "每 forward 专家 demand load"),
    "expert_evictions_per_forward": (0.15, "up", "每 forward 专家驱逐"),
    "memory_peak_bytes": (0.05, "up", "VRAM 峰值"),
    "events_live_cleanup": (0.10, "up", "cleanup 残留 event"),
    "live_leases_cleanup": (0.10, "up", "cleanup 残留 lease"),
}


def run_check(agg, ref):
    cur = agg["groups"].get("canonical_t16") or agg["groups"].get("canonical")
    if not cur:
        return {"verdict": "SKIP (no canonical group)", "rows": []}
    ref_groups = ref.get("groups", {})
    ref_canon = ref_groups.get("canonical_t16") or ref_groups.get("canonical")
    if not ref_canon:
        # ref may be a single-run metrics JSON
        if ref.get("gpu"):
            ref_canon = {"median": ref}
        else:
            return {"verdict": "SKIP (reference has no canonical group)", "rows": []}
    cm, rm = cur["median"], ref_canon["median"]
    rows = []
    hard_fail = False
    for key, (tol, direction, label) in DEFAULT_THRESHOLDS.items():
        cv, rv = cm.get(key), rm.get(key)
        if cv is None or rv is None or rv == 0:
            continue
        delta = (cv - rv) / rv
        if direction == "up":
            ok = delta <= tol
        else:
            ok = delta >= -tol
        verdict = "PASS" if ok else "FAIL"
        if not ok:
            hard_fail = True
        rows.append({
            "name": label,
            "ref": f"{rv:.4g}",
            "cur": f"{cv:.4g}",
            "delta": f"{delta * 100:+.1f}%",
            "thr": f"≤ +{tol * 100:.0f}%",
            "verdict": verdict,
        })
    # Correctness: generated ids must match reference when available.
    ref_ids = None
    if ref_canon.get("runs"):
        ref_ids = (ref_canon["runs"][0] or {}).get("generated_ids")
    elif ref.get("generated_ids"):
        ref_ids = ref["generated_ids"]
    cur_ids = None
    if cur.get("runs"):
        cur_ids = cur["runs"][0].get("generated_ids")
    if ref_ids and cur_ids and ref_ids != cur_ids:
        rows.append({"name": "生成 token ids 一致性", "ref": str(ref_ids)[:40],
                     "cur": str(cur_ids)[:40], "delta": "mismatch", "thr": "exact", "verdict": "FAIL"})
        hard_fail = True
    # Cross-rep determinism
    if not cm.get("generated_ids_consistent", True):
        rows.append({"name": "同参数多轮生成一致性", "ref": "same", "cur": "diff",
                     "delta": "n/a", "thr": "exact", "verdict": "FAIL"})
        hard_fail = True
    return {"verdict": "FAIL" if hard_fail else "PASS", "rows": rows}


def _linfit_slope(xs, ys):
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _ref_canonical_median(ref):
    if not ref:
        return None
    rg = ref.get("groups", {})
    rc = rg.get("canonical_t16") or rg.get("canonical")
    if rc:
        return rc.get("median")
    if ref.get("gpu"):
        return ref
    return None


def run_capacity_check(agg, ref=None, vram_probe=None, expected_ids=None,
                       vram_limit_gib=None, vram_delta_bytes=None):
    """Capacity-aware gate (a7c2f36+).

    Unlike the legacy w6 gate (which treats the 102-slot capacity expansion as
    a regression), this gate checks the *invariants* of the bounded pool:
      1. physical VRAM peak under a hard MiB ceiling (1Hz probe);
      2. cleanup events_live flat across the N sweep (W7-03 leak slope);
      3. every expert pool lease count <= slots_per_layer (slot cap);
      4. cleanup leases <= stats leases per pool (teardown release accounting);
      5. total cleanup leases under a structural ceiling and late-slope
         projection at N=64 cannot breach it (no unbounded per-token growth);
      6. canonical decode/sync/H2D/eviction non-regression vs same-capacity ref;
      7. generated ids exact + cross-rep deterministic;
      8. suite VRAM returns to baseline (delta after-before).
    """
    cfg = dict(CAPACITY_DEFAULTS)
    if vram_limit_gib is not None:
        cfg["vram_peak_limit_gib"] = vram_limit_gib
    rows = []
    warnings = []
    hard_fail = False

    def add(name, cur, thr, verdict, ref="", detail=""):
        nonlocal hard_fail
        if verdict == "FAIL":
            hard_fail = True
        if verdict == "WARN":
            warnings.append(f"{name}: {cur}")
        rows.append({"name": name, "ref": ref, "cur": cur, "threshold": thr,
                     "verdict": verdict, "detail": detail})

    series = agg.get("capacity_series") or []

    # ---- 1. physical VRAM peak -------------------------------------------
    if vram_probe and vram_probe.get("vram_peak_bytes") is not None:
        peak = int(vram_probe["vram_peak_bytes"])
        limit = int(cfg["vram_peak_limit_gib"] * 2 ** 30)
        add("物理 VRAM 峰值 (1Hz rocm-smi)",
            f"{peak / 2**30:.3f} GiB", f"≤ {cfg['vram_peak_limit_gib']:.0f} GiB",
            "PASS" if peak <= limit else "FAIL",
            detail=f"samples={vram_probe.get('samples')} peak_mib={vram_probe.get('vram_peak_mib')}")
    else:
        add("物理 VRAM 峰值 (1Hz rocm-smi)", "n/a",
            f"≤ {cfg['vram_peak_limit_gib']:.0f} GiB", "WARN",
            detail="未提供 vram_summary.json（run_perf --capacity-gate 会自动探针）")

    # ---- 2. events_live flat slope --------------------------------------
    ev_pts = [(p["n"], p["events_live_cleanup"]) for p in series
              if p.get("events_live_cleanup") is not None]
    if len(ev_pts) >= 2:
        xs = [n for n, _ in ev_pts]
        ys = [v for _, v in ev_pts]
        slope = _linfit_slope(xs, ys)
        spread = max(ys) - min(ys)
        ok = spread <= cfg["events_range_tol"] and (
            slope is not None and abs(slope) <= cfg["events_slope_abs_per_token"])
        add("cleanup events_live 斜率≈0 (W7-03)",
            f"range={spread}, slope={slope:+.4f}/tok, values={ys}",
            f"range≤{cfg['events_range_tol']}, abs(slope)≤{cfg['events_slope_abs_per_token']}",
            "PASS" if ok else "FAIL",
            detail="恒定 140 = 池化/事件基线；随 N 线性增长即 event 泄漏回归")
    else:
        add("cleanup events_live 斜率≈0 (W7-03)", "n/a", "需 cap_n1/8/20/32/36", "WARN")

    # ---- 3+4+5. per-pool caps, release accounting, total ceiling --------
    cap_runs = []
    for label, g in agg.get("groups", {}).items():
        if re.fullmatch(r"cap_n\d+", label):
            cap_runs.extend(g.get("runs", []))
    cap_runs.sort(key=lambda r: int(re.fullmatch(r"cap_n(\d+)", r["label"]).group(1)))

    ceiling_info = None
    if cap_runs:
        slot_cap = None
        expert_pools = 0
        nonexpert_pools = 0
        violations = []
        max_total = 0
        max_total_n = None
        lease_by_n = {}
        for r in cap_runs:
            # N must come from the cap_nN group/run label: the suite-level CLI
            # parse passes one global --max-tokens (16) to every run, so
            # r["max_tokens"] is not the actual sweep length.
            nm = re.fullmatch(r"cap_n(\d+)", str(r.get("label") or r.get("run_id") or ""))
            n = int(nm.group(1)) if nm else r.get("max_tokens")
            slots = (r.get("expert_cache") or {}).get("slots_per_layer")
            if slots is None:
                slots = (r.get("expert_cumulative") or {}).get("slots_per_layer")
            if slots:
                slot_cap = int(slots)
            cpools = r.get("pools_cleanup") or []
            spools = {p.get("name"): p for p in (r.get("pools_stats") or [])}
            exp_n = sum(1 for p in cpools if str(p.get("name", "")).startswith("w4_expert_"))
            ne_n = len(cpools) - exp_n
            expert_pools = max(expert_pools, exp_n)
            nonexpert_pools = max(nonexpert_pools, ne_n)
            total_ll = 0
            expert_ll = 0
            cmem = r.get("memory_cleanup") or {}
            if cmem.get("used_bytes") is not None and cmem.get("pool_total_bytes") is not None \
                    and cmem["used_bytes"] > cmem["pool_total_bytes"]:
                violations.append(
                    f"n={n} cleanup used {cmem['used_bytes']} > pool_total {cmem['pool_total_bytes']}")
            for p in cpools:
                name = p.get("name", "")
                ll = int(p.get("live_leases", 0))
                total_ll += ll
                if name.startswith("w4_expert_"):
                    expert_ll += ll
                if name.startswith("w4_expert_") and slot_cap and ll > slot_cap:
                    violations.append(f"n={n} {name} cleanup leases {ll} > slots {slot_cap}")
                sp = spools.get(name)
                if sp is not None and ll > int(sp.get("live_leases", 0)):
                    violations.append(f"n={n} {name} cleanup {ll} > stats {sp.get('live_leases')} (teardown 未归还)")
                if p.get("used_bytes") is not None and p.get("capacity_bytes") is not None \
                        and p["used_bytes"] > p["capacity_bytes"]:
                    violations.append(f"n={n} {name} used {p['used_bytes']} > cap {p['capacity_bytes']}")
            lease_by_n[n] = {"total": total_ll, "expert": expert_ll,
                             "slots": slot_cap, "expert_pools": exp_n}
            if total_ll > max_total:
                max_total, max_total_n = total_ll, n
        if slot_cap and expert_pools:
            expert_ceiling = expert_pools * slot_cap
            ceiling = (expert_ceiling
                       + nonexpert_pools * cfg["nonexpert_lease_per_pool"]
                       + cfg["nonexpert_lease_fixed"])
            ceiling_info = {"expert_pools": expert_pools, "slots_per_layer": slot_cap,
                            "expert_ceiling_leases": expert_ceiling,
                            "nonexpert_pools": nonexpert_pools, "ceiling_leases": ceiling,
                            "max_cleanup_leases": max_total, "max_at_n": max_total_n,
                            "by_n": lease_by_n}
            add("专家池槽位硬顶 (每池 ≤ slots_per_layer)",
                f"expert_pools={expert_pools}, slots={slot_cap}, max_total={max_total}@n{max_total_n}",
                "每池 ≤ 102；cleanup≤stats 逐池归还",
                "PASS" if not violations else "FAIL",
                detail="; ".join(violations[:5]) + (f" (+{len(violations)-5} more)" if len(violations) > 5 else ""))
            add("cleanup lease 结构性容量上限",
                f"max={max_total}@n{max_total_n}", f"≤ {ceiling} (expert {expert_ceiling} + 非专家余量)",
                "PASS" if max_total <= ceiling else "FAIL")
            # Saturation-aware late-interval slope.  Use the LAST two N points
            # (n32->n36 in the gate series).  The final fill of the expert
            # slots is bounded and expected, so the leak slope is judged ONLY
            # when expert pools are at the hard ceiling in BOTH endpoints
            # (no expert slot left to absorb growth).  While the expert
            # ceiling is not reached at the previous point, the interval is
            # fill phase: positive slope is observation/WARN only; the hard
            # per-pool cap and structural ceiling rows above always bind.
            npts = sorted(lease_by_n)
            if len(npts) >= 2:
                n_prev, n_last = npts[-2], npts[-1]
                prev, last = lease_by_n[n_prev], lease_by_n[n_last]
                slope_last = ((last["total"] - prev["total"]) / (n_last - n_prev)
                              if n_last > n_prev else 0.0)
                sat_tol = max(2, int(0.001 * expert_ceiling))
                expert_at_cap_last = last["expert"] >= expert_ceiling - sat_tol
                expert_at_cap_prev = prev["expert"] >= expert_ceiling - sat_tol
                expert_saturated = expert_at_cap_last and expert_at_cap_prev
                proj = last["total"] + (cfg["project_n"] - n_last) * slope_last
                if expert_saturated and slope_last > cfg["high_n_slope_per_token"] and proj > ceiling:
                    add("饱和后 lease 斜率≈0 且外推不越顶",
                        f"n{n_prev}->n{n_last} slope={slope_last:+.2f}/tok, proj@64={proj:.0f}, "
                        f"expert={last['expert']}/{expert_ceiling}",
                        f"两端点均在 expert 硬顶；slope≤{cfg['high_n_slope_per_token']}/tok 且 proj≤{ceiling}",
                        "FAIL", detail="专家槽位两端点已满，但 cleanup lease 仍线性增长并外推越顶：疑似逐 token lease 泄漏")
                elif expert_saturated:
                    add("饱和后 lease 斜率≈0 且外推不越顶",
                        f"n{n_prev}->n{n_last} slope={slope_last:+.2f}/tok, proj@64={proj:.0f}, "
                        f"expert={last['expert']}/{expert_ceiling}",
                        f"两端点均在 expert 硬顶；slope≤{cfg['high_n_slope_per_token']}/tok 且 proj≤{ceiling}",
                        "PASS")
                else:
                    add("末段 lease 斜率观察（专家槽位填充期，不判 FAIL）",
                        f"n{n_prev}->n{n_last} slope={slope_last:+.2f}/tok, proj@64={proj:.0f}, "
                        f"expert={prev['expert']}->{last['expert']}/{expert_ceiling} "
                        f"(prev_at_cap={expert_at_cap_prev}, last_at_cap={expert_at_cap_last})",
                        "填充期允许增长；硬顶/逐池 cap/归还口径始终生效", "PASS",
                        detail="末段仍在填充 expert 槽位或仅末端到顶，斜率不构成泄漏证据；"
                               "若下一台阶两端点均满后仍增长再判 FAIL。硬顶与归还口径已单独校验。")
        else:
            add("专家池槽位硬顶", "slots/pool 元数据缺失", "slots_per_layer", "WARN")
    else:
        add("专家池槽位硬顶 / 归还口径", "无 cap_n* 组", "需 --capacity-gate", "WARN")

    # ---- 6. perf non-regression vs same-capacity ref --------------------
    rm = _ref_canonical_median(ref)
    cur_canon = agg["groups"].get("canonical_t16") or agg["groups"].get("canonical")
    if rm and cur_canon:
        cm = cur_canon["median"]
        perf_keys = [
            ("decode_ms_median", "decode 时延中位", cfg["decode_regress_tol"], "up"),
            ("host_syncs_per_forward", "每 forward host_syncs", cfg["host_syncs_regress_tol"], "up"),
            ("h2d_bytes_per_forward", "每 forward H2D", cfg["h2d_regress_tol"], "up"),
            ("d2h_bytes_per_forward", "每 forward D2H", cfg["d2h_regress_tol"], "up"),
            ("expert_demand_loads_per_forward", "每 forward demand load", cfg["demand_loads_regress_tol"], "up"),
            ("expert_evictions_per_forward", "每 forward eviction", cfg["evictions_regress_tol"], "up"),
        ]
        for key, label, tol, direction in perf_keys:
            cv, rv = cm.get(key), rm.get(key)
            if cv is None or rv is None or rv == 0:
                continue
            delta = (cv - rv) / rv
            ok = delta <= tol if direction == "up" else delta >= -tol
            add(label, f"{cv:.4g}", f"ref {rv:.4g} ({delta*100:+.1f}%, 阈 ≤+{tol*100:.0f}%)",
                "PASS" if ok else "FAIL", ref=f"{rv:.4g}")
    else:
        add("canonical 性能不回归 (同容量基线)", "n/a", "需 --capacity-check REF.json", "WARN")

    # ---- 7. ids exact ----------------------------------------------------
    if cur_canon:
        ids_list = [r.get("generated_ids") for r in cur_canon.get("runs", []) if r.get("generated_ids")]
        consistent = len({json.dumps(x) for x in ids_list}) <= 1
        expected = expected_ids
        match = True
        if expected and ids_list:
            match = all(x == expected for x in ids_list)
        add("canonical ids 确定性/一致性",
            f"runs={len(ids_list)}, cross-rep={'same' if consistent else 'DIFF'}, "
            f"vs expected={'match' if match else 'MISMATCH'}",
            "跨轮一致且等于固定 expected ids",
            "PASS" if consistent and match else "FAIL")

    # ---- 8. VRAM return delta ------------------------------------------
    if vram_delta_bytes is not None:
        limit = cfg["vram_delta_after_suite_mib"] * 2 ** 20
        add("套件后 VRAM 回到基线 (before→after)",
            f"delta={vram_delta_bytes} B ({vram_delta_bytes/2**20:.1f} MiB)",
            f"≤ {cfg['vram_delta_after_suite_mib']} MiB",
            "PASS" if abs(vram_delta_bytes) <= limit else "FAIL")

    verdict = "FAIL" if hard_fail else ("WARN" if warnings else "PASS")
    return {"verdict": verdict, "rows": rows, "warnings": warnings,
            "series": series, "ceiling": ceiling_info,
            "vram_probe": vram_probe, "config": cfg}


def _mdcell(x):
    return str("" if x is None else x).replace("|", "\\|").replace("\n", "<br>")


def gate_to_md(title, gate):
    if not gate:
        return f"# {title}\n\n（未运行该门）\n"
    lines = [f"# {title}", "", f"**总体结论: {gate.get('verdict')}**", ""]
    if gate.get("rows"):
        lines += ["| 检查 | 当前 | 阈值/参考 | 判定 | 备注 |", "|---|---|---|:--:|---|"]
        for row in gate["rows"]:
            lines.append("| {name} | {cur} | {threshold} | **{verdict}** | {detail} |".format(
                name=_mdcell(row.get("name", "")), cur=_mdcell(row.get("cur", "")),
                threshold=_mdcell(row.get("threshold", row.get("thr", ""))),
                verdict=_mdcell(row.get("verdict", "")),
                detail=_mdcell(row.get("detail", row.get("delta", "")))))
        lines.append("")
    for w in gate.get("warnings") or []:
        lines += [f"WARN: {w}", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="*", help="run dirs or run root(s)")
    ap.add_argument("--legacy-w6", action="store_true", help="input is a W6 audit log dir")
    ap.add_argument("--prompt-n", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--check", default=None, help="legacy w6 threshold gate: reference aggregate/run JSON")
    ap.add_argument("--capacity-check", default=None, help="capacity-aware gate reference aggregate JSON")
    ap.add_argument("--vram-probe-json", default=None, help="vram_peak_probe.sh vram_summary.json")
    ap.add_argument("--vram-limit-gib", type=float, default=None)
    ap.add_argument("--vram-delta-bytes", type=int, default=None, help="suite after-before VRAM delta")
    ap.add_argument("--expected-ids", default=None, help="space/comma separated canonical ids")
    ap.add_argument("--extract-gates", default=None, help="extract gate JSON/MD from an aggregate metrics.json")
    ap.add_argument("--out-dir", default=None, help="output dir for --extract-gates")
    ap.add_argument("--label", default=None, help="override group label (legacy mode)")
    ap.add_argument("--meta", default=None, help="JSON string of report meta")
    args = ap.parse_args()

    if args.extract_gates:
        agg = json.loads(Path(args.extract_gates).read_text())
        outdir = Path(args.out_dir or Path(args.extract_gates).parent)
        outdir.mkdir(parents=True, exist_ok=True)
        old = agg.get("regression")
        cap = agg.get("capacity_gate")
        written = []
        # Only emit artifacts for gates that actually ran; a pure MTP sweep
        # suite has neither and must not leave misleading "null" gate files.
        if old is not None:
            (outdir / "gate_old_w6.json").write_text(json.dumps(old, ensure_ascii=False, indent=2))
            (outdir / "gate_old_w6.md").write_text(
                gate_to_md("旧 w6 性能门（DEFAULT_THRESHOLDS，阈值未改）", old))
            written.append("gate_old_w6")
        if cap is not None:
            (outdir / "gate_capacity.json").write_text(json.dumps(cap, ensure_ascii=False, indent=2))
            (outdir / "gate_capacity.md").write_text(
                gate_to_md("容量感知门（capacity gate，102 槽口径）", cap))
            written.append("gate_capacity")
        print(f"gates extracted to {outdir}: {', '.join(written) if written else '(none ran)'}")
        return 0

    runs = []
    if args.legacy_w6:
        for d in args.inputs:
            runs.append(build_run(Path(d), legacy=True, prompt_n=args.prompt_n or 5,
                                  max_tokens=args.max_tokens or 16,
                                  label=args.label or "w6_dae0f85_single"))
    else:
        for raw in args.inputs:
            p = Path(raw)
            if (p / "stats.json").exists() or (p / "qwen_gpu_stats.json").exists():
                runs.append(build_run(p, prompt_n=args.prompt_n, max_tokens=args.max_tokens))
            elif p.is_dir():
                found = sorted([q for q in p.iterdir() if q.is_dir() and
                                ((q / "stats.json").exists() or (q / "qwen_gpu_stats.json").exists())])
                if found:
                    for q in found:
                        runs.append(build_run(q, prompt_n=args.prompt_n, max_tokens=args.max_tokens))
                else:
                    # maybe root itself is a legacy dir
                    if (p / "qwen_gpu_stats.json").exists():
                        runs.append(build_run(p, legacy=True, prompt_n=args.prompt_n or 5,
                                              max_tokens=args.max_tokens or 16,
                                              label=p.name))
            else:
                print(f"skip missing: {p}", file=sys.stderr)

    if not runs:
        print("no runs parsed", file=sys.stderr)
        return 2

    agg = aggregate(runs)
    check = None
    if args.check:
        ref = json.loads(Path(args.check).read_text())
        check = run_check(agg, ref)
        agg["regression"] = check
    cap_check = None
    if args.capacity_check:
        cap_ref = json.loads(Path(args.capacity_check).read_text())
        vram_probe = None
        if args.vram_probe_json and Path(args.vram_probe_json).exists():
            vram_probe = json.loads(Path(args.vram_probe_json).read_text())
        expected_ids = None
        if args.expected_ids:
            expected_ids = [int(x) for x in re.split(r"[\s,]+", args.expected_ids.strip()) if x]
        cap_check = run_capacity_check(
            agg, ref=cap_ref, vram_probe=vram_probe, expected_ids=expected_ids,
            vram_limit_gib=args.vram_limit_gib, vram_delta_bytes=args.vram_delta_bytes)
        agg["capacity_gate"] = cap_check
    meta = json.loads(args.meta) if args.meta else None
    md = render_markdown(agg, check=check, meta=meta, cap_check=cap_check)

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(agg, ensure_ascii=False, indent=2))
    if args.out_md:
        Path(args.out_md).write_text(md)
    if not args.out_json and not args.out_md:
        print(md)
    if (check and check["verdict"] == "FAIL") or (cap_check and cap_check["verdict"] == "FAIL"):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
