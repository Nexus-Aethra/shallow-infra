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
            "retired_leases_cleanup": ("memory_cleanup", "retired_leases"),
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
    return {"schema": "shallow-infra-perf-aggregate/v1", "groups": out_groups,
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


def render_markdown(agg, ref=None, check=None, meta=None):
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

    # Regression
    if check:
        lines.append("## 5. 回归门（vs 参考基线）")
        lines.append("")
        lines.append("| 指标 | 参考 | 当前中位 | 变化 | 阈值 | 判定 |")
        lines.append("|---|---:|---:|---:|---:|:--:|")
        for row in check["rows"]:
            lines.append("| {name} | {ref} | {cur} | {delta} | {thr} | {verdict} |".format(**row))
        lines.append("")
        lines.append(f"**总体结论: {check['verdict']}**")
        lines.append("")

    lines.append("## 6. 复现")
    lines.append("")
    lines.append("```bash")
    lines.append("cd /home/wpp/si-wt/gpu-audit")
    lines.append("bash engine/tests/perf/run_perf.sh --full   # 全量（3 轮 + sweep + once），flock 串行")
    lines.append("bash engine/tests/perf/run_perf.sh --quick   # 快速单轮冒烟")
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="*", help="run dirs or run root(s)")
    ap.add_argument("--legacy-w6", action="store_true", help="input is a W6 audit log dir")
    ap.add_argument("--prompt-n", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--check", default=None, help="reference aggregate/run JSON")
    ap.add_argument("--label", default=None, help="override group label (legacy mode)")
    ap.add_argument("--meta", default=None, help="JSON string of report meta")
    args = ap.parse_args()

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
    meta = json.loads(args.meta) if args.meta else None
    md = render_markdown(agg, check=check, meta=meta)

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(agg, ensure_ascii=False, indent=2))
    if args.out_md:
        Path(args.out_md).write_text(md)
    if not args.out_json and not args.out_md:
        print(md)
    if check and check["verdict"] == "FAIL":
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
