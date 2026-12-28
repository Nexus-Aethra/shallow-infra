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
    # Stage 3 async contract (shallow-infra-async/v1).  Candidates may emit it at
    # top level "async", or under runtime.async / runtime.gpu.async.  The whole
    # dict is preserved verbatim so new leaves parse without parser changes.
    async_block = None
    for cand in (stats.get("async"), rt.get("async"), gpu.get("async")):
        if isinstance(cand, dict) and cand:
            async_block = cand
            break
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
            ("host_syncs_decode", gpu.get("host_syncs_decode")),
            ("host_syncs_prefill", gpu.get("host_syncs_prefill")),
            ("h2d_bytes_decode", gpu.get("h2d_bytes_decode")),
            ("d2h_bytes_decode", gpu.get("d2h_bytes_decode")),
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
        "async": async_block or {},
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

    # Stage 3 coarse upper-bound normalization.  The a7c2 baseline has no
    # decode-scoped counters: total counters include prefill, so dividing by
    # decode tokens yields an explicit UPPER BOUND, never a pass/fail value.
    async_block = ex.get("async", {}) or {}
    async_derived = {}
    if n_dec_fwd:
        hs_dec = async_block.get("host_syncs_decode")
        if hs_dec is None:
            hs_dec = gpu.get("host_syncs_decode")
        h2d_dec = async_block.get("h2d_bytes_decode")
        if h2d_dec is None:
            h2d_dec = gpu.get("h2d_bytes_decode")
        async_derived = {
            "decode_n": n_dec_fwd,
            "host_syncs_per_decode_token_total_upper":
                (gpu.get("host_syncs") / n_dec_fwd) if gpu.get("host_syncs") is not None else None,
            "host_syncs_per_decode_token_decode_scoped":
                (hs_dec / n_dec_fwd) if isinstance(hs_dec, (int, float)) else None,
            "h2d_bytes_per_decode_token_total_upper":
                (gpu.get("h2d_bytes") / n_dec_fwd) if gpu.get("h2d_bytes") is not None else None,
            "h2d_bytes_per_decode_token_decode_scoped":
                (h2d_dec / n_dec_fwd) if isinstance(h2d_dec, (int, float)) else None,
            "demand_loads_per_decode_token_upper":
                (ec.get("demand_loads") / n_dec_fwd) if ec.get("demand_loads") is not None else None,
        }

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
        "async": ex.get("async", {}),
        "async_derived": async_derived,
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
            "decode_n": ("forwards", "decode_n"),
            "async_host_syncs_total": ("async", "host_syncs_total"),
            "async_host_syncs_decode": ("async", "host_syncs_decode"),
            "async_host_syncs_prefill": ("async", "host_syncs_prefill"),
            "async_decode_tokens": ("async", "decode_tokens"),
            "async_demand_miss_count": ("async", "demand_miss", "count"),
            "async_demand_miss_wait_ms_total": ("async", "demand_miss", "wait_ms_total"),
            "async_demand_miss_wait_ms_max": ("async", "demand_miss", "wait_ms_max"),
            "async_steady_count": ("async", "demand_miss", "steady_state_count"),
            "async_steady_wait_ms": ("async", "demand_miss", "steady_state_wait_ms"),
            "async_warmup_tokens": ("async", "demand_miss", "warmup_tokens"),
            "async_demand_async_loads": ("async", "demand_miss", "async_loads"),
            "async_demand_blocking_loads": ("async", "demand_miss", "blocking_loads"),
            "async_evict_host_drained": ("async", "eviction", "host_drained_count"),
            "async_evict_async_marker": ("async", "eviction", "async_marker_count"),
            "async_evict_host_wait_ms": ("async", "eviction", "host_drain_wait_ms"),
            "async_h2d_bytes_decode": ("async", "h2d_bytes_decode"),
            "async_d2h_bytes_decode": ("async", "d2h_bytes_decode"),
            "async_events_slope": ("async", "events_live_slope"),
            "async_prefetch_hits": ("async", "prefetch", "hits"),
            "async_prefetch_loads": ("async", "prefetch", "loads"),
            "async_prefetch_dropped": ("async", "prefetch", "dropped"),
            "async_prefetch_yield": ("async", "prefetch", "yield"),
            "async_predictor_params": ("async", "predictor", "params"),
            "async_predictor_probs_d2h": ("async", "predictor", "probs_d2h_per_token"),
        }
        med = {k: med_of(rs, p) for k, p in scalar_paths.items()}

        # Generic flattening of the whole async contract so future candidate
        # leaves are aggregated without parser edits.  Numeric leaves -> median;
        # string leaves -> first non-empty value; host_sync_breakdown is a
        # per-boundary dict and gets its own median dict.
        def _flatten_numeric(d, prefix=""):
            out = {}
            if isinstance(d, dict):
                for k, v in d.items():
                    key = f"{prefix}.{k}" if prefix else str(k)
                    if isinstance(v, bool):
                        continue
                    if isinstance(v, (int, float)):
                        out[key] = v
                    elif isinstance(v, dict):
                        out.update(_flatten_numeric(v, key))
            return out

        flat_keys = set()
        flat_by_run = []
        strings = {}
        bd_keys = set()
        bd_by_run = []
        for r in rs:
            ab = r.get("async") or {}
            flat = _flatten_numeric(ab)
            flat_by_run.append(flat)
            flat_keys.update(flat)
            for k, v in ab.items():
                if isinstance(v, str) and v and k not in strings:
                    strings[k] = v
            pred = ab.get("predictor")
            if isinstance(pred, dict):
                for k, v in pred.items():
                    if isinstance(v, str) and v and f"predictor.{k}" not in strings:
                        strings[f"predictor.{k}"] = v
            bd = ab.get("host_sync_breakdown")
            if isinstance(bd, dict):
                bd_by_run.append(bd)
                bd_keys.update(bd.keys())
        med["async_flat"] = {
            k: _median([f[k] for f in flat_by_run if k in f]) for k in sorted(flat_keys)
        }
        med["async_strings"] = strings
        bd_med = {}
        for k in sorted(bd_keys):
            vals = [bd[k] for bd in bd_by_run if isinstance(bd.get(k), (int, float))]
            bd_med[k] = _median(vals) if vals else None
        med["async_breakdown"] = bd_med
        # Coarse upper-bound normalization from run-level derived fields.
        for dk in ("host_syncs_per_decode_token_total_upper",
                   "host_syncs_per_decode_token_decode_scoped",
                   "h2d_bytes_per_decode_token_total_upper",
                   "h2d_bytes_per_decode_token_decode_scoped",
                   "demand_loads_per_decode_token_upper"):
            med[dk] = _median([(r.get("async_derived") or {}).get(dk) for r in rs
                               if (r.get("async_derived") or {}).get(dk) is not None])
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


def render_markdown(agg, ref=None, check=None, meta=None, cap_check=None,
                    async_check=None):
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

    if async_check:
        lines.append("## 8. 异步门（Stage 3：真异步 GPU 融合验收，ASYNC_DEFAULTS）")
        lines.append("")
        lines.append(f"**总体结论: {async_check.get('verdict')}**"
                     "（FAIL 阻断；WARN 需人工确认；UNKNOWN 表示埋点缺失，不得假 PASS）")
        lines.append("")
        ss = async_check.get("static_summary")
        if ss:
            lines.append(f"静态扫描：active={ss.get('active')} / total={ss.get('total')}，"
                         f"allowlisted={ss.get('allowlisted')}，by_severity={ss.get('by_severity')}，"
                         f"git={ss.get('git_head')}{' dirty' if ss.get('git_dirty') else ''}"
                         f"{(' untracked=' + str(ss.get('untracked_count'))) if isinstance(ss.get('untracked_count'), int) else ''}")
            lines.append("")
        lines.append("| 检查 | 当前 | 阈值/参考 | 判定 | 备注 |")
        lines.append("|---|---|---|:--:|---|")
        for row in async_check.get("rows", []):
            lines.append("| {name} | {cur} | {threshold} | **{verdict}** | {detail} |".format(
                name=_mdcell(row.get("name", "")), cur=_mdcell(row.get("cur", "")),
                threshold=_mdcell(row.get("threshold", "")),
                verdict=_mdcell(row.get("verdict", "")), detail=_mdcell(row.get("detail", ""))))
        lines.append("")
        bp = async_check.get("breakdown_per_token")
        if bp:
            lines.append("boundary 拆分（每 decode token，中位）：")
            lines.append("")
            lines.append("| boundary | syncs/token |")
            lines.append("|---|---:|")
            for k, v in sorted(bp.items(), key=lambda kv: -(kv[1] or 0)):
                lines.append(f"| {_mdcell(k)} | {v:.3f} |" if isinstance(v, (int, float))
                             else f"| {_mdcell(k)} | {_mdcell(v)} |")
            lines.append("")
        if async_check.get("warnings"):
            lines.append("**WARN 项（不阻断，需人工确认）：**")
            for w in async_check["warnings"]:
                lines.append(f"- {w}")
            lines.append("")
    else:
        lines.append("## 8. 异步门（Stage 3：真异步 GPU 融合验收）")
        lines.append("")
        lines.append("本套件未传 `--async-gate`（或 parser 未收到 `--async-static-json`）；"
                     "异步门结论见 `gate_async.{json,md}` 与 "
                     "`docs/reports/STAGE3_PERF_GATE_PLAN.md`。旧 w6 门与容量门阈值冻结，"
                     "与本门分开报告。")
        lines.append("")

    lines.append("## 9. 复现")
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
    lines.append("# Stage 3 异步门（静态检查器 + 异步契约 + 旧门/容量门独立）")
    lines.append("bash engine/tests/perf/run_perf.sh --capacity-gate --async-gate \\")
    lines.append("  --async-baseline engine/tests/perf/baselines/a7c2f36_stage3_async_baseline.json \\")
    lines.append("  --expected-ids 11751 13 561 6511 314 9338 369 524 6924 13 14833 11 279 6511 314 9338")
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


# ---------------------------------------------------------------------------
# Stage 3 true-async GPU fusion gate
# ---------------------------------------------------------------------------
ASYNC_DEFAULTS = {
    # Ordinary decode must have <=1 host-visible sync per token, and only the
    # logits/sampling boundary is allowed to be host-visible.
    "host_syncs_decode_per_token_hard": 1.0,
    # Token-boundary batched broker.poll is a non-blocking drain; reported with
    # a soft cap, never counted as a blocking sync.
    "broker_poll_per_token_soft": 2.0,
    # Steady-state demand-miss host wait must be ~0 (warmup excluded).
    "steady_wait_ms_per_token": 1.0,
    # Predictor quality target (WARN only): design target ~10 demand misses/tok.
    "target_demand_miss_per_token": 10.0,
    # H2D bytes/token vs same-scope ref: +15% WARN (prefetch policy may shift).
    "h2d_regress_warn_tol": 0.15,
    # TPS regression vs the a7c2 BEFORE baseline: >10% FAIL.  There is
    # deliberately NO absolute TPS floor: 2.5 TPS is the false-async blocking
    # chain, not a hardware ceiling, and must not be accepted as a target.
    "tps_regress_fail_tol": 0.10,
    "vram_peak_limit_gib": 14.0,
    "vram_delta_after_suite_mib": 256,
    "events_slope_abs_per_token": 0.1,
    "events_range_tol": 2,
}

# Boundary classification for host_sync_breakdown (contract v1).
LOGITS_BOUNDARY_RE = re.compile(r"^logits", re.I)
BROKER_POLL_BOUNDARY_RE = re.compile(r"broker.*poll|batch.*poll", re.I)


def _async_ref_median(ref):
    if not ref:
        return None
    if isinstance(ref.get("canonical_median"), dict):
        return ref["canonical_median"]
    return _ref_canonical_median(ref)


def _norm_ws(s):
    return " ".join((s or "").split())


def run_async_check(agg, static=None, ref=None, expected_ids=None,
                    expected_text=None, vram_probe=None, vram_delta_bytes=None,
                    vram_limit_gib=None, tps_regress_tol=None):
    """Stage 3 acceptance gate: prove the host-blocking chain is gone.

    Three evidence sources are combined:
      1. static checker JSON (check_async_blocking.py) -- P0/P1/P2 patterns;
      2. runtime async contract block (shallow-infra-async/v1) from stats;
      3. existing canonical/capacity aggregates (TPS, ids/text, VRAM, slope).
    Missing instrumentation is WARN/UNKNOWN, never a fake PASS.  The legacy
    w6 gate and the capacity gate are reported separately and their thresholds
    are frozen; this gate has its own ASYNC_DEFAULTS.
    """
    cfg = dict(ASYNC_DEFAULTS)
    if vram_limit_gib is not None:
        cfg["vram_peak_limit_gib"] = vram_limit_gib
    if tps_regress_tol is not None:
        cfg["tps_regress_fail_tol"] = tps_regress_tol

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

    cur_canon = agg["groups"].get("canonical_t16") or agg["groups"].get("canonical")
    cm = cur_canon["median"] if cur_canon else {}
    af = cm.get("async_flat", {}) or {}
    astr = cm.get("async_strings", {}) or {}
    bd = cm.get("async_breakdown", {}) or {}
    decode_tokens = af.get("decode_tokens")
    if decode_tokens is None:
        decode_tokens = cm.get("decode_n")
    decode_n = cm.get("decode_n")

    # ---- 1. static blocking-pattern scan ----------------------------------
    if not static:
        add("静态宿主阻塞扫描 (ASYNC-001..009)", "未提供 --async-static-json",
            "候选树必须经 check_async_blocking.py 扫描", "WARN",
            detail="无静态证据时不能判定阻塞链已清除；运行 run_perf --async-gate 会自动扫描")
        static_summary = None
    else:
        findings = static.get("findings", []) or []
        active = [f for f in findings if not f.get("allowlisted")]
        allowed = [f for f in findings if f.get("allowlisted")]
        by_sev = {}
        for f in active:
            by_sev[f["severity"]] = by_sev.get(f["severity"], 0) + 1
        p0 = [f for f in active if f["severity"] == "P0"]
        p1 = [f for f in active if f["severity"] == "P1"]
        p2 = [f for f in active if f["severity"] == "P2"]
        git_info = static.get("git") if isinstance(static.get("git"), dict) else {}
        static_summary = {
            "verdict": static.get("verdict"),
            "total": len(findings), "active": len(active),
            "allowlisted": len(allowed), "by_severity": by_sev,
            "git_head": static.get("git_head") or git_info.get("head"),
            "git_dirty": static.get("git_dirty") if static.get("git_dirty") is not None
                         else git_info.get("dirty"),
            "untracked_count": static.get("untracked_count"),
        }
        head = static_summary["git_head"] or "?"
        dirty = " dirty" if static_summary["git_dirty"] else ""
        untracked = static_summary.get("untracked_count")
        untracked_s = f", untracked={untracked}" if isinstance(untracked, int) else ""
        if p0:
            locs = "; ".join(f"{f['id']} {f['file']}:{f['line']}" for f in p0[:8])
            add("P0 宿主阻塞模式（demand/evict 内 eventSync+poll）",
                f"{len(p0)} 处 active: {locs}",
                "ASYNC-001/002 清零；allowlist 必须写明理由/owner/过期",
                "FAIL", detail=f"git {head}{dirty}{untracked_s}；完整证据见 async_static.md")
        else:
            add("P0 宿主阻塞模式（demand/evict 内 eventSync+poll）",
                "0 active" + (f"（{len(allowed)} allowlisted）" if allowed else ""),
                "ASYNC-001/002 清零", "PASS",
                detail=f"git {head}{dirty}{untracked_s}")
        if p1:
            locs = "; ".join(f"{f['id']} {f['file']}:{f['line']} {f.get('boundary','')}"
                             for f in p1[:8])
            add("P1 逐层同步/host-probs 边界清单",
                f"{len(p1)} 处 active（{locs}）",
                "decode 热路径上的逐层 D2H/compute sync 必须由 runtime boundary 对账清零或入 allowlist",
                "WARN", detail="静态清单不等于运行时阻塞；需与 host_sync_breakdown 对账")
        else:
            add("P1 逐层同步/host-probs 边界清单", "0 active", "逐层 boundary 清零或 allowlist", "PASS")
        if p2:
            add("P2 其余宿主同步清单（expert 子系统 / MTP adapter teardown 等）",
                f"{len(p2)} 处 active（" +
                "; ".join(f"{f['id']} {f['file']}:{f['line']}" for f in p2[:6]) + "）",
                "逐一确认是否在 decode 热路径；prefill/容量增长/teardown 路径可 allowlist",
                "WARN")
        mtp8 = [f for f in active if f.get("id") == "ASYNC-008"]
        mtp9 = [f for f in active if f.get("id") == "ASYNC-009"]
        if mtp8 or mtp9:
            add("MTP GPU adapter 宿主同步（ASYNC-008 热路径 / 009 teardown）",
                f"008 hot={len(mtp8)}（" +
                "; ".join(f"{f['file']}:{f['line']} {f.get('symbol','')}" for f in mtp8[:8]) +
                f"）；009 teardown/init/rollback={len(mtp9)}",
                "阶段 3 待办：MTP draft step 改设备侧事件链/异步 copy；release 排空允许保留",
                "WARN" if mtp8 else "PASS",
                detail="opt-in SI_MTP_GPU=1；静态清点，运行时口径需 mtp_gpu 分段计数器对账")
        if allowed:
            add("allowlist 命中（保留证据，不静默消失）",
                f"{len(allowed)} 条", "理由/owner/expires 齐全", "WARN",
                detail="; ".join(f"{f['id']} {f['file']}:{f['line']} — {f.get('allowlist_reason')}"
                                 for f in allowed[:5]))

    # ---- 2. host_syncs/token with boundary classification -----------------
    total_bd = sum(v for v in bd.values() if isinstance(v, (int, float))) if bd else None
    if bd and decode_tokens:
        blocking = {}
        logits = {}
        broker = {}
        for k, v in bd.items():
            if not isinstance(v, (int, float)):
                continue
            if LOGITS_BOUNDARY_RE.search(k):
                logits[k] = v
            elif BROKER_POLL_BOUNDARY_RE.search(k):
                broker[k] = v
            else:
                blocking[k] = v
        b_total = sum(blocking.values())
        l_total = sum(logits.values())
        p_total = sum(broker.values())
        b_per = b_total / decode_tokens
        l_per = l_total / decode_tokens
        p_per = p_total / decode_tokens
        add("decode 阻塞类 host_syncs/token（boundary 全口径）",
            f"{b_per:.3f}（{b_total:.0f}/{decode_tokens:.0f} tok；"
            f"host-visible 合计 {total_bd/decode_tokens:.3f}/tok）",
            f"≤ {cfg['host_syncs_decode_per_token_hard']:.1f}/token，且仅 logits 边界可宿主同步",
            "PASS" if b_per <= cfg["host_syncs_decode_per_token_hard"] + 1e-9 else "FAIL",
            detail="blocking 明细: " + ", ".join(f"{k}={v:.0f}" for k, v in
                                                  sorted(blocking.items(), key=lambda kv: -kv[1])[:10]))
        add("logits/sampling 边界 host_syncs/token",
            f"{l_per:.3f}（{l_total:.0f}）",
            "≤ 1.0/token（每 token 一次采样边界）",
            "PASS" if l_per <= 1.0 + 1e-9 else "FAIL",
            detail="; ".join(f"{k}={v:.0f}" for k, v in logits.items()) or "breakdown 无 logits 键")
        if broker:
            add("token 边界 broker 批量 poll/token（非阻塞 drain，软限）",
                f"{p_per:.3f}（{p_total:.0f}）",
                f"≤ {cfg['broker_poll_per_token_soft']:.1f}/token（软限 WARN；不得在 demand/evict 内逐个 poll）",
                "PASS" if p_per <= cfg["broker_poll_per_token_soft"] + 1e-9 else "WARN",
                detail="; ".join(f"{k}={v:.0f}" for k, v in broker.items()))
        gate_breakdown = {k: (v / decode_tokens if isinstance(v, (int, float)) else v)
                          for k, v in bd.items()}
    elif af.get("host_syncs_decode") is not None and decode_tokens:
        per = af["host_syncs_decode"] / decode_tokens
        add("decode host_syncs/token（无 boundary 拆分，按 decode 总数）",
            f"{per:.3f}（{af['host_syncs_decode']:.0f}/{decode_tokens:.0f}）",
            f"≤ {cfg['host_syncs_decode_per_token_hard']:.1f}/token；需补 host_sync_breakdown 才能确认边界",
            "PASS" if per <= cfg["host_syncs_decode_per_token_hard"] + 1e-9 else "FAIL",
            detail="候选未上报 host_sync_breakdown，无法区分 logits 与阻塞边界，建议补埋点")
        gate_breakdown = None
    else:
        upper = cm.get("host_syncs_per_decode_token_total_upper")
        add("decode host_syncs/token（分口径缺失，UNKNOWN）",
            (f"粗上界 {upper:.1f}/token（total {cm.get('host_syncs')}/decode_n={decode_n}，含 prefill）"
             if upper is not None else "无任何 host_syncs 数据"),
            "需 async.host_syncs_decode + host_sync_breakdown；粗上界含 prefill，不能据此判达标",
            "WARN",
            detail="旧 a7c2 基线只有全口径计数器；WARN 表示证据不足，不得判 PASS")
        gate_breakdown = None
    add("host_syncs 总量 / 每 forward（连续性对照）",
        f"{cm.get('host_syncs')} / {cm.get('host_syncs_per_forward') and round(cm['host_syncs_per_forward'], 1)}",
        "与旧门口径一致，仅作趋势对照", "PASS",
        detail="旧 w6 门阈值冻结，由 gate_old_w6 独立判定")

    # ---- 3. demand miss wait ----------------------------------------------
    dm_count = af.get("demand_miss.count")
    if dm_count is not None or af.get("demand_miss.steady_state_count") is not None:
        steady_n = af.get("demand_miss.steady_state_count") or 0
        steady_ms = af.get("demand_miss.steady_state_wait_ms") or 0.0
        wait_total = af.get("demand_miss.wait_ms_total")
        blocking_loads = af.get("demand_miss.blocking_loads")
        async_loads = af.get("demand_miss.async_loads")
        add("稳态 demand_miss 宿主等待次数（warmup 除外）",
            f"steady={steady_n}, total_miss={dm_count}, blocking_loads={blocking_loads}, async_loads={async_loads}",
            "steady_state_count=0（demand 不得 eventSync+poll）",
            "PASS" if steady_n == 0 else "FAIL",
            detail=f"wait_ms_total={wait_total}, wait_ms_max={af.get('demand_miss.wait_ms_max')}")
        if decode_tokens:
            per_tok = steady_ms / decode_tokens
            add("稳态 demand_miss 等待 ms/token",
                f"{per_tok:.4f}（steady_wait_ms={steady_ms:.1f}/{decode_tokens:.0f} tok）",
                f"≤ {cfg['steady_wait_ms_per_token']:.1f} ms/token",
                "PASS" if per_tok <= cfg["steady_wait_ms_per_token"] else "FAIL")
            if dm_count is not None:
                miss_per_tok = dm_count / decode_tokens
                add("demand miss/token（预测器质量目标，非阻塞）",
                    f"{miss_per_tok:.2f}/token（count={dm_count:.0f}）",
                    f"设计目标 ≈ {cfg['target_demand_miss_per_token']:.0f}/token；"
                    "超出说明预取/预测质量不足，应改进 21M MLP 与 prefetch 策略",
                    "PASS" if miss_per_tok <= cfg["target_demand_miss_per_token"] * 1.5 else "WARN",
                    detail="miss 只影响性能；正确性不依赖预测器，miss 走异步高优预取")
        if blocking_loads:
            add("阻塞式 demand load 计数（含 warmup）",
                f"{blocking_loads}", "稳态应为 0；warmup 可计但需单列", "WARN")
    else:
        add("demand_miss_wait 埋点", "未上报 async.demand_miss.*",
            "需 count/wait_ms_total/wait_ms_max/steady_state_*/async_loads/blocking_loads",
            "WARN", detail="静态 ASYNC-001 仍会对 demand 内 eventSync+poll 判 P0")

    # ---- 4. eviction host drain -------------------------------------------
    hd = af.get("eviction.host_drained_count")
    if hd is not None or af.get("eviction.async_marker_count") is not None:
        add("eviction 宿主排空次数（eventSync+poll 复用槽位）",
            f"host_drained={hd}, async_marker={af.get('eviction.async_marker_count')}, "
            f"wait_ms={af.get('eviction.host_drain_wait_ms')}",
            "host_drained_count=0；evict 走 compute marker + copy stream wait / EVICTING 延迟回收",
            "PASS" if (hd or 0) == 0 else "FAIL")
    else:
        add("eviction host drain 埋点", "未上报 async.eviction.*",
            "需 host_drained_count/async_marker_count/host_drain_wait_ms", "WARN",
            detail="静态 ASYNC-002 覆盖 evictSlot lambda 内 eventSync+poll")

    # ---- 5. H2D bytes/token ----------------------------------------------
    h2d_dec = af.get("h2d_bytes_decode")
    if h2d_dec is not None and decode_tokens:
        h2d_per = h2d_dec / decode_tokens
        scope = "decode 分口径"
    elif cm.get("h2d_bytes") is not None and decode_n:
        h2d_per = cm.get("h2d_bytes") / decode_n
        scope = "粗上界（total/decode_n，含 prefill）"
    else:
        h2d_per, scope = None, "无数据"
    if h2d_per is not None:
        rm = _async_ref_median(ref)
        ref_per = None
        ref_scope = ""
        if rm:
            if rm.get("async_h2d_bytes_decode") is not None and decode_tokens:
                ref_per = rm["async_h2d_bytes_decode"] / decode_tokens
                ref_scope = "decode 分口径"
            elif rm.get("h2d_bytes") is not None and rm.get("decode_n"):
                ref_per = rm["h2d_bytes"] / rm["decode_n"]
                ref_scope = "粗上界"
        if ref_per:
            delta = (h2d_per - ref_per) / ref_per
            add(f"H2D bytes/token（{scope}）",
                f"{h2d_per/2**20:.2f} MiB/token vs ref {ref_per/2**20:.2f}（{ref_scope}，{delta*100:+.1f}%）",
                f"同口径对比，超 +{cfg['h2d_regress_warn_tol']*100:.0f}% WARN（预取策略可改变流量）",
                "PASS" if delta <= cfg["h2d_regress_warn_tol"] else "WARN",
                ref=f"{ref_per:.0f} B/tok")
        else:
            add(f"H2D bytes/token（{scope}）", f"{h2d_per/2**20:.2f} MiB/token",
                "缺少同口径 ref；仅记录，不判回归", "WARN")
        if af.get("d2h_bytes_decode") is not None and decode_tokens:
            add("D2H bytes/token（decode 分口径）",
                f"{af['d2h_bytes_decode']/decode_tokens/2**20:.3f} MiB/token",
                "probs/ids/weights 应仅在 token 边界异步 D2H ring 回收", "PASS")

    # ---- 6. prefetch yield/hits/loads/dropped -----------------------------
    pf_hits = af.get("prefetch.hits")
    pf_loads = af.get("prefetch.loads")
    pf_drop = af.get("prefetch.dropped")
    pf_yield = af.get("prefetch.yield")
    if pf_hits is None:
        pf_hits = cm.get("expert_prefetch_hits")
        pf_loads = cm.get("expert_prefetch_loads")
        pf_drop = cm.get("expert_prefetch_dropped")
        pf_yield = cm.get("expert_prefetch_yield")
    if pf_hits is not None or pf_loads is not None:
        yld = pf_yield if pf_yield is not None else (
            (pf_hits / pf_loads) if pf_hits is not None and pf_loads else None)
        yld_s = f"{yld:.4f}" if isinstance(yld, (int, float)) else "n/a"
        add("prefetch yield/hits/loads/dropped",
            f"yield={yld_s}, hits={pf_hits}, "
            f"loads={pf_loads}, dropped={pf_drop}",
            "yield 需显著高于 a7c2 的 0.2341（预测器/调度改进）；dropped 需可解释",
            "WARN" if (pf_drop or 0) > 0 else "PASS",
            detail="yield=命中的有效预取/预取 load 数；dropped 为置信门丢弃，需报告原因")

    # ---- 7. events_live slope --------------------------------------------
    series = agg.get("capacity_series") or []
    ev_pts = [(p["n"], p["events_live_cleanup"]) for p in series
              if p.get("events_live_cleanup") is not None]
    slope = af.get("events_live_slope")
    if len(ev_pts) >= 2:
        xs = [n for n, _ in ev_pts]
        ys = [v for _, v in ev_pts]
        s = _linfit_slope(xs, ys)
        spread = max(ys) - min(ys)
        ok = spread <= cfg["events_range_tol"] and (
            s is not None and abs(s) <= cfg["events_slope_abs_per_token"])
        add("events_live 斜率≈0（N sweep 复用容量门序列）",
            f"slope={s:+.4f}/tok, range={spread}, values={ys}",
            f"|slope|≤{cfg['events_slope_abs_per_token']}, range≤{cfg['events_range_tol']}",
            "PASS" if ok else "FAIL")
    elif isinstance(slope, (int, float)):
        add("events_live 斜率（候选上报）", f"{slope:+.4f}/tok",
            f"|slope|≤{cfg['events_slope_abs_per_token']}",
            "PASS" if abs(slope) <= cfg["events_slope_abs_per_token"] else "FAIL")
    else:
        add("events_live 斜率", "无 cap_n* 序列且未上报 async.events_live_slope",
            "需 --capacity-gate 套件或候选埋点", "WARN")

    # ---- 8. lease growth (delegated to capacity gate) --------------------
    cap_gate = agg.get("capacity_gate")
    if cap_gate is not None:
        add("lease 无增长/无泄漏（复用容量门结论，不重复判定）",
            f"capacity_gate={cap_gate.get('verdict')}",
            "容量门硬顶/归还口径独立冻结",
            "PASS" if cap_gate.get("verdict") != "FAIL" else "FAIL",
            detail="详见 gate_capacity.md；异步门不修改其阈值")
    else:
        add("lease 无增长（容量门未运行）", "未跑 --capacity-gate",
            "lease 泄漏由独立容量门覆盖；建议同套件补跑", "WARN")

    # ---- 9. TPS (no absolute floor; regression vs before baseline) -------
    tps = cm.get("decode_tps_median")
    rm = _async_ref_median(ref)
    ref_tps = (rm or {}).get("decode_tps_median")
    if tps is not None:
        if ref_tps:
            delta = (tps - ref_tps) / ref_tps
            add("decode TPS 对 a7c2 before 基线回归",
                f"{tps:.3f} TPS vs ref {ref_tps:.3f}（{delta*100:+.1f}%）",
                f"回落 >{cfg['tps_regress_fail_tol']*100:.0f}% FAIL（不设绝对 TPS 地板）",
                "PASS" if delta >= -cfg["tps_regress_fail_tol"] else "FAIL",
                ref=f"{ref_tps:.3f} TPS",
                detail="2.5 TPS 是假异步/宿主阻塞链产物，不是 MI50 上限；阶段3 目标是消除阻塞链后实测提升")
        else:
            add("decode TPS（无 before ref，仅记录）", f"{tps:.3f} TPS",
                "建议 --async-baseline a7c2f36_stage3_async_baseline.json", "PASS",
                detail="明确不设绝对 TPS 地板；禁止把 2.5 TPS 当硬件上限接受")

    # ---- 10. ids/text parity ---------------------------------------------
    if cur_canon:
        ids_list = [r.get("generated_ids") for r in cur_canon.get("runs", [])
                    if r.get("generated_ids")]
        ids_consistent = len({json.dumps(x) for x in ids_list}) <= 1
        ids_match = True
        if expected_ids and ids_list:
            ids_match = all(x == expected_ids for x in ids_list)
        add("ids 精确对拍（跨轮 + expected）",
            f"runs={len(ids_list)}, cross-rep={'same' if ids_consistent else 'DIFF'}, "
            f"expected={'match' if ids_match else ('MISMATCH' if expected_ids else 'n/a')}",
            "必须逐 token 完全一致（异步预取不得影响正确性）",
            "PASS" if ids_consistent and ids_match else "FAIL")
        hashes = cm.get("stdout_hashes") or []
        text_same = len(hashes) <= 1
        text_match = True
        text_detail = f"sha16={hashes}"
        if expected_text:
            norm_exp = _norm_ws(expected_text)
            missing = []
            for r in cur_canon.get("runs", []):
                txt = ""
                lf = r.get("log_files") or {}
                sp = lf.get("stdout")
                if sp and Path(sp).exists():
                    txt = Path(sp).read_text(errors="replace")
                elif r.get("stdout_text"):
                    txt = r["stdout_text"]
                if norm_exp not in _norm_ws(txt):
                    missing.append(r.get("run_id"))
            text_match = not missing
            text_detail += f"; expected-text {'match' if text_match else 'MISSING in ' + ','.join(missing[:3])}"
        add("text 精确对拍（stdout sha 跨轮" + (" + 期望片段" if expected_text else "") + "）",
            f"cross-rep={'same' if text_same else 'DIFF'}; {text_detail}",
            "stdout 文本必须与基线逐字一致；异步只允许改变时序",
            "PASS" if text_same and text_match else "FAIL")

    # ---- 11. physical VRAM + suite delta ----------------------------------
    if vram_probe and vram_probe.get("vram_peak_bytes") is not None:
        peak = int(vram_probe["vram_peak_bytes"])
        limit = int(cfg["vram_peak_limit_gib"] * 2 ** 30)
        add("物理 VRAM 峰值 (1Hz rocm-smi)", f"{peak/2**30:.3f} GiB",
            f"≤ {cfg['vram_peak_limit_gib']:.0f} GiB",
            "PASS" if peak <= limit else "FAIL",
            detail=f"samples={vram_probe.get('samples')}")
    else:
        add("物理 VRAM 峰值 (1Hz rocm-smi)", "n/a",
            f"≤ {cfg['vram_peak_limit_gib']:.0f} GiB", "WARN",
            detail="未提供 vram_summary.json")
    if vram_delta_bytes is not None:
        limit = cfg["vram_delta_after_suite_mib"] * 2 ** 20
        add("套件后 VRAM 回到基线 (before→after)",
            f"delta={vram_delta_bytes} B ({vram_delta_bytes/2**20:.1f} MiB)",
            f"|delta|≤{cfg['vram_delta_after_suite_mib']} MiB；历史空闲基线 88,506,368 B±驱动底噪",
            "PASS" if abs(vram_delta_bytes) <= limit else "FAIL")

    # ---- 12. predictor shape ---------------------------------------------
    kind = astr.get("predictor.kind") or af.get("predictor.kind")
    probs_d2h = af.get("predictor.probs_d2h_per_token")
    params = af.get("predictor.params")
    if kind:
        k = str(kind).lower()
        if "mlp" in k or "async_ring" in k or "ring" in k and "topk" not in k:
            add("预测器形态（真 21M MLP / 异步 ring）",
                f"kind={kind}, params={params}, probs_d2h/tok={probs_d2h}",
                "阶段3 目标：21.04M int8≈21MB CPU sidecar MLP 或可验证更强模型；probs 走 token 边界异步 ring",
                "PASS")
        else:
            add("预测器形态（仍是 host probs TopKArgmax）",
                f"kind={kind}, params={params}, probs_d2h/tok={probs_d2h}",
                "需替换为 21M MLP sidecar/更强可验证模型并去逐层 submitHostProbs",
                "WARN")
    else:
        add("预测器形态", "未上报 async.predictor.kind",
            "需上报 kind/params/probs_d2h_per_token；静态 ASYNC-004 同步检查", "WARN")

    verdict = "FAIL" if hard_fail else ("WARN" if warnings else "PASS")
    return {"schema": "shallow-infra-async-gate/v1", "verdict": verdict,
            "rows": rows, "warnings": warnings,
            "static_summary": static_summary, "breakdown_per_token": gate_breakdown,
            "config": cfg}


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
    ap.add_argument("--async-check", default=None, help="Stage3 async gate reference baseline JSON")
    ap.add_argument("--async-static-json", default=None, help="check_async_blocking.py JSON output")
    ap.add_argument("--expected-text", default=None, help="expected stdout text fragment for text parity")
    ap.add_argument("--async-vram-limit-gib", type=float, default=None)
    ap.add_argument("--async-tps-regress-tol", type=float, default=None)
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
        asyn = agg.get("async_gate")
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
        if asyn is not None:
            (outdir / "gate_async.json").write_text(json.dumps(asyn, ensure_ascii=False, indent=2))
            (outdir / "gate_async.md").write_text(
                gate_to_md("阶段 3 异步门（true-async GPU fusion，ASYNC_DEFAULTS）", asyn))
            written.append("gate_async")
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
    async_check = None
    if args.async_check or args.async_static_json:
        async_ref = None
        if args.async_check:
            async_ref = json.loads(Path(args.async_check).read_text())
        static_json = None
        if args.async_static_json and Path(args.async_static_json).exists():
            static_json = json.loads(Path(args.async_static_json).read_text())
        expected_ids_async = None
        if args.expected_ids:
            expected_ids_async = [int(x) for x in re.split(r"[\s,]+", args.expected_ids.strip()) if x]
        vram_probe_async = None
        if args.vram_probe_json and Path(args.vram_probe_json).exists():
            vram_probe_async = json.loads(Path(args.vram_probe_json).read_text())
        async_check = run_async_check(
            agg, static=static_json, ref=async_ref,
            expected_ids=expected_ids_async, expected_text=args.expected_text,
            vram_probe=vram_probe_async, vram_delta_bytes=args.vram_delta_bytes,
            vram_limit_gib=args.async_vram_limit_gib,
            tps_regress_tol=args.async_tps_regress_tol)
        agg["async_gate"] = async_check
    meta = json.loads(args.meta) if args.meta else None
    md = render_markdown(agg, check=check, meta=meta, cap_check=cap_check,
                         async_check=async_check)

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(agg, ensure_ascii=False, indent=2))
    if args.out_md:
        Path(args.out_md).write_text(md)
    if not args.out_json and not args.out_md:
        print(md)
    if ((check and check["verdict"] == "FAIL")
            or (cap_check and cap_check["verdict"] == "FAIL")
            or (async_check and async_check["verdict"] == "FAIL")):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
