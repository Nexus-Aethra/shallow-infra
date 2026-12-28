#!/usr/bin/env python3
"""Validate W5 runtime stats and optional MTP stats from a real GPU run.

Prefetch accounting semantics (W7-Predictor fix, 2026-12-28):

* ``expert_cache.prefetch_loads`` -- number of REAL asynchronous prefetch H2D
  loads issued (predicted non-current expert missing from the resident pool).
* ``expert_cache.prefetch_hits``  -- STRICT lifecycle yield: demand admissions
  served by a resident generation that was loaded by the prefetch path and had
  not been demand-consumed yet.  One count per prefetch load at most, so
  ``prefetch_hits <= prefetch_loads``; when ``prefetch_loads == 0`` the strict
  hit count MUST also be 0.
* ``expert.cumulative.prediction_hits`` -- planning-time "prediction hit": a
  predicted non-current expert was already resident, so no H2D was needed
  (residency overlap / prediction coverage).  This is the metric that used to
  be mislabeled ``prefetch_hits`` (e.g. 3874 with prefetch_loads=0); it can be
  large even when no prefetch load is ever issued.

The ``runtime.predictor.prefetch_hits/prefetch_loads`` keys are compatibility
aliases forwarded by EngineRuntime from the same ExpertCache global stats and
must equal ``runtime.expert_cache.*``.
"""
import json
import os
import sys


def _u(d, key):
    try:
        return int(d.get(key, 0) or 0)
    except (TypeError, ValueError):
        return 0


def check_normal(stats_path, expected_ids=None):
    with open(stats_path, encoding="utf-8") as f:
        d = json.load(f)
    runtime = d.get("runtime", {})
    pred = runtime.get("predictor", {})
    ec = runtime.get("expert_cache", {})
    expert = d.get("expert", {})
    cum = expert.get("cumulative", {}) if isinstance(expert, dict) else {}
    epred = expert.get("predictor", {}) if isinstance(expert, dict) else {}

    # The actual-expert feedback closure (evaluateActualExperts) must be live:
    # the sidecar compares every MoE layer's predicted top-k against the real
    # routed experts and accumulates overlap hits.
    compared = _u(pred, "compared")
    hits = _u(pred, "hits")
    assert compared > 0, f"predictor feedback compared={compared}, expected > 0"
    assert hits > 0, f"predictor feedback hits={hits}, expected > 0"

    # ---- Prefetch accounting coherence (W7-Predictor issue d) ----------
    loads = _u(ec, "prefetch_loads")
    strict_hits = _u(ec, "prefetch_hits")
    dropped = _u(ec, "prefetch_dropped")

    # Strict lifecycle invariant: a prefetch load can be demand-consumed at
    # most once as a "prefetch hit"; nothing can be a hit without a load.
    assert strict_hits <= loads, (
        f"prefetch_hits({strict_hits}) must be <= prefetch_loads({loads}); "
        "strict hits are demand yields of actual prefetch H2D loads")
    if loads == 0:
        assert strict_hits == 0, (
            f"prefetch_loads=0 but prefetch_hits={strict_hits}; impossible "
            "under strict lifecycle semantics")

    # EngineRuntime forwards the same ExpertCache counters under the legacy
    # runtime.predictor alias; the two output blocks must not diverge.
    alias_loads = _u(pred, "prefetch_loads")
    alias_hits = _u(pred, "prefetch_hits")
    assert alias_loads == loads, (
        f"runtime.predictor.prefetch_loads({alias_loads}) != "
        f"runtime.expert_cache.prefetch_loads({loads})")
    assert alias_hits == strict_hits, (
        f"runtime.predictor.prefetch_hits({alias_hits}) != "
        f"runtime.expert_cache.prefetch_hits({strict_hits})")

    # qwen4_stats.cpp emits the authoritative cumulative block in the same
    # --stats-out JSON (runtime-injected expert cache path).
    assert isinstance(cum, dict) and cum, (
        "expert.cumulative block missing: Qwen4Engine was not injected with "
        "the EngineRuntime expert cache")
    cum_loads = _u(cum, "prefetch_loads")
    cum_hits = _u(cum, "prefetch_hits")
    prediction_hits = _u(cum, "prediction_hits")
    cum_dropped = _u(cum, "prefetch_dropped")
    assert cum_loads == loads, f"expert.cumulative.prefetch_loads {cum_loads} != {loads}"
    assert cum_hits == strict_hits, f"expert.cumulative.prefetch_hits {cum_hits} != {strict_hits}"
    assert cum_dropped == dropped, f"prefetch_dropped mismatch {cum_dropped} != {dropped}"
    assert prediction_hits >= 0

    # The reported strict yield rate must match hits/loads (0 when no load).
    rate = float(cum.get("prefetch_hit_rate", 0.0) or 0.0)
    if loads > 0:
        assert abs(rate - strict_hits / loads) < 1e-3, (
            f"prefetch_hit_rate={rate} inconsistent with {strict_hits}/{loads}")
    else:
        assert rate == 0.0, f"prefetch_hit_rate must be 0 with zero loads, got {rate}"

    # Planning funnel.  Legacy binaries only emit the three original outcomes;
    # W9 admission adds prefetch_throttled + prefetch_candidates so the exact
    # identity becomes candidates == hits + loads + dropped + throttled.
    throttled = _u(ec, "prefetch_throttled")
    candidates = _u(ec, "prefetch_candidates")
    funnel = prediction_hits + loads + dropped + throttled
    assert funnel >= loads
    if candidates > 0:
        assert candidates == funnel, (
            f"planning funnel mismatch: candidates={candidates} != "
            f"prediction_hits({prediction_hits})+loads({loads})+"
            f"dropped({dropped})+throttled({throttled})={funnel}")
        # Throttle reason breakdown must sum to the total.
        tb = (_u(ec, "throttled_prefill") + _u(ec, "throttled_cap") +
              _u(ec, "throttled_watermark"))
        assert tb == throttled, (
            f"throttle breakdown {tb} != throttled total {throttled}")

    # ---- W9-01 runtime schema alignment with expert.cumulative -----------
    # The runtime.expert_cache block must carry the same headline counters as
    # the authoritative top-level block instead of drifting to a flat schema.
    rt_pred_hits = _u(ec, "prediction_hits")
    if rt_pred_hits:
        assert rt_pred_hits == prediction_hits, (
            f"runtime.ec.prediction_hits {rt_pred_hits} != "
            f"expert.cumulative.prediction_hits {prediction_hits}")
    slots = _u(ec, "slots_per_layer")
    num_layers = _u(ec, "num_layers")
    total_slots = _u(ec, "total_slots")
    if slots > 0:
        assert num_layers > 0, "num_layers missing alongside slots_per_layer"
        assert total_slots == slots * num_layers, (
            f"total_slots {total_slots} != slots {slots} * layers {num_layers}")
    if "dropped" in pred or "dropped" in epred:
        rt_pred_dropped = _u(pred, "dropped")
        top_pred_dropped = _u(epred, "dropped")
        if top_pred_dropped:
            assert rt_pred_dropped == top_pred_dropped, (
                f"runtime.predictor.dropped {rt_pred_dropped} != "
                f"expert.predictor.dropped {top_pred_dropped}")
    # runtime.predictor aliases for the W9 fields.
    assert _u(pred, "prefetch_dropped") == dropped
    assert _u(pred, "prediction_hits") == prediction_hits

    # W9 phase-tagged expert H2D bytes must partition the expert-tier total.
    h2d_pre = _u(ec, "h2d_bytes_prefill")
    h2d_dec = _u(ec, "h2d_bytes_decode")
    h2d_total = _u(ec, "h2d_bytes")
    if h2d_pre + h2d_dec > 0 or "h2d_bytes_prefill" in ec:
        assert h2d_pre + h2d_dec == h2d_total, (
            f"phase H2D {h2d_pre}+{h2d_dec} != expert h2d_bytes {h2d_total}")

    # W9-B/A2 async demand lifecycle (additive; default-off path must stay at
    # zero and the counters must be internally coherent when enabled).
    a_loads = _u(ec, "async_demand_loads")
    a_waits = _u(ec, "async_demand_wait_events")
    a_final = _u(ec, "async_demand_finalized")
    a_wait_slots = _u(ec, "demand_miss_wait_slots")
    a_wait_ns = _u(ec, "demand_miss_wait_ns")
    for k in ("async_demand_loads", "async_demand_wait_events",
              "async_demand_finalized", "demand_miss_wait_slots",
              "demand_miss_wait_ns"):
        assert k in ec, f"expert_cache.{k} missing (stale engine binary?)"
    assert a_final >= a_loads, (
        f"async_demand_finalized {a_final} < loads {a_loads}; "
        "issued async demand slots must all finalize")
    assert a_waits >= a_loads * 3 or a_loads == 0, (
        "each async demand slot arms 3 matrix waits (gate/up/down)")
    if a_loads == 0 and a_final == 0:
        # Default-off legacy path: no async lifecycle counters at all.
        assert a_waits == 0 and a_wait_slots == 0 and a_wait_ns == 0, (
            "async counters non-zero while async_demand_loads=0")
    # After the compute fence + endStep, steady-state finalization must not
    # host-block; any counted wait is recorded with positive nanoseconds.
    if a_wait_slots > 0:
        assert a_wait_ns > 0, "demand_miss_wait_slots>0 but wait_ns=0"

    # W9-02 poll instrumentation: the per-layer poll path runs 40x/forward and
    # each legacy poll performs a global broker sweep in VRAM mode.
    assert _u(ec, "layer_poll_calls") > 0
    assert _u(ec, "global_poll_calls") > 0
    assert _u(ec, "global_poll_ns") >= 0
    assert _u(ec, "forward_boundaries") >= 0
    assert _u(ec, "prefill_plans") + _u(ec, "decode_plans") > 0

    # ---- Core runtime invariants ------------------------------------------
    # runtime.statsJson() nests gpu/memory/page_cache under "runtime" and has
    # no scalar token counter; predictor submissions + expert demand traffic
    # prove the 16-token forward actually ran.
    assert _u(pred, "submitted") > 0
    assert _u(ec, "demand_hits") + _u(ec, "demand_loads") > 0
    assert isinstance(runtime.get("gpu"), dict)
    assert isinstance(runtime.get("memory"), dict)
    assert isinstance(runtime.get("page_cache"), dict)

    # ---- W7-01 unified async sync pipeline (additive; absent on old bins) --
    # Union merge (PR #3 + W9-B): A's W7 sync-pipeline assertions are kept
    # verbatim alongside B's W9/async/v1 assertions above.  The W5_STATS_OK
    # block below uses epred (defined once at the top of check_normal).
    gc = d.get("gpu_chain", {}) if isinstance(d.get("gpu_chain"), dict) else {}
    sp = gc.get("sync_pipeline") if isinstance(gc, dict) else None
    if isinstance(sp, dict):
        assert sp.get("enabled") is True, sp
        tokens = _u(sp, "tokens")
        generation = _u(sp, "generation")
        assert tokens > 0 and generation == tokens, (tokens, generation)
        # MoE slot-map / assignment fences must be non-blocking stream waits.
        assert _u(sp, "compute_waits") > 0, "expected compute-stream fence waits"
        assert _u(sp, "wait_fallbacks") == 0, sp
        # Exactly one TOKEN-boundary host sync (lm_head logits) per forward.
        assert _u(sp, "boundary_syncs") == tokens, (
            "boundary_syncs must equal forwards (one lm_head sync each)",
            _u(sp, "boundary_syncs"), tokens)
        reasons = sp.get("host_sync_reasons")
        assert isinstance(reasons, list) and len(reasons) == 8, reasons
        gpu = runtime.get("gpu", {}) if isinstance(runtime.get("gpu"), dict) else {}
        total_host_syncs = _u(gpu, "host_syncs")
        assert sum(int(x) for x in reasons) == total_host_syncs, (
            "host_sync_reasons buckets must partition runtime.gpu.host_syncs",
            reasons, total_host_syncs)
        # Event pool is bounded and reused; live lease map must not grow huge.
        assert _u(sp, "event_pool_free") <= 4096, sp
        assert _u(sp, "event_pool_reused") > 0, sp
        assert _u(gpu, "events_live") < 5000, _u(gpu, "events_live")
        # Normal decode/forward path must not fall back to CPU matvec.
        assert _u(gc, "cpu_matvec_calls") == 0, gc
        per_fwd = total_host_syncs / tokens if tokens else 0.0
        # P1 no-regression ceiling vs the W9 main baseline 12229/20 = 611.5
        # host_syncs/forward; the two per-MoE-layer map/assign event syncs
        # were replaced by stream waits.  Stage-3 target is <=1 host-visible
        # sync per decode token (device-resident activation chain).
        assert per_fwd <= 700.0, (per_fwd, total_host_syncs, tokens)
        print("W7_SYNC_OK", json.dumps({
            "tokens": tokens,
            "compute_waits": _u(sp, "compute_waits"),
            "copy_waits": _u(sp, "copy_waits"),
            "wait_fallbacks": _u(sp, "wait_fallbacks"),
            "boundary_syncs": _u(sp, "boundary_syncs"),
            "event_pool_created": _u(sp, "event_pool_created"),
            "event_pool_reused": _u(sp, "event_pool_reused"),
            "event_pool_free": _u(sp, "event_pool_free"),
            "events_live": _u(gpu, "events_live"),
            "host_syncs": total_host_syncs,
            "host_syncs_per_forward": round(per_fwd, 2),
            "host_sync_reasons": reasons,
        }, ensure_ascii=False))
    else:
        print("W7_SYNC_INFO: gpu_chain.sync_pipeline absent (old binary?)")

    print("W5_STATS_OK", json.dumps({
        "predictor_compared": compared,
        "predictor_hits": hits,
        "predictor_dropped": _u(epred, "dropped"),
        "prefetch_loads": loads,
        "prefetch_hits_strict": strict_hits,
        "prediction_hits_resident": prediction_hits,
        "prefetch_dropped": dropped,
        "prefetch_throttled": throttled,
        "prefetch_candidates": candidates,
        "planning_funnel": funnel,
        "prefetch_yield_rate": round(rate, 4),
        "prediction_resident_rate": cum.get("prediction_resident_rate"),
        "demand_hits": _u(ec, "demand_hits"),
        "demand_loads": _u(ec, "demand_loads"),
        "evictions": _u(ec, "evictions"),
        "slots_per_layer": slots,
        "total_slots": total_slots,
        "h2d_bytes_prefill": _u(ec, "h2d_bytes_prefill"),
        "h2d_bytes_decode": _u(ec, "h2d_bytes_decode"),
        "global_poll_calls": _u(ec, "global_poll_calls"),
        "global_poll_ns": _u(ec, "global_poll_ns"),
        "async_demand_loads": a_loads,
        "async_demand_finalized": a_final,
        "demand_miss_wait_slots": a_wait_slots,
        "demand_miss_wait_ns": a_wait_ns,
    }, ensure_ascii=False))
    if loads == 0:
        print("W5_STATS_INFO: no prefetch H2D issued this workload; "
              "predicted set was covered by resident slots "
              f"(prediction_hits={prediction_hits}).")


def check_mtp(stats_path, expected_ids=None):
    with open(stats_path, encoding="utf-8") as f:
        d = json.load(f)
    mtp = d.get("mtp", {})
    runtime = d.get("runtime", {})
    # main.cpp emits enabled as an integer 0/1 and the real field names are
    # drafts_proposed / drafts_accepted / ids.
    assert int(mtp.get("enabled", 0)) == 1, mtp
    drafts = _u(mtp, "drafts_proposed")
    accepted = _u(mtp, "drafts_accepted")
    assert drafts > 0, mtp
    assert accepted > 0, mtp
    assert accepted <= drafts, (accepted, drafts)
    assert float(mtp.get("acceptance_rate", 0.0) or 0.0) > 0.0, mtp
    if expected_ids:
        ids = mtp.get("ids", [])
        assert ids == [int(x) for x in expected_ids.split()], (ids, expected_ids)

    # W8-04 schema: the MTP stats always carry the shadow/committed split now.
    for key in ("gpu_shadow_forwards", "gpu_committed_forwards"):
        assert key in mtp, f"missing {key} in mtp stats"
        assert _u(mtp, key) >= 0

    # W8-01: GPU MTP is an explicit opt-in.  run_w5_tests.sh passes --mtp-gpu
    # and sets SI_W5_EXPECT_MTP_GPU=1; the default (CPU) smoke only checks ids.
    expect_gpu = os.environ.get("SI_W5_EXPECT_MTP_GPU", "0") == "1"
    mg = d.get("mtp_gpu")
    if expect_gpu:
        assert int(mtp.get("gpu_enabled", 0)) == 1, mtp
        assert isinstance(mg, dict), "expected mtp_gpu stats object"
        assert mg.get("session_valid") is True, mg
        assert int(mg.get("session_invalidations", 0)) == 0, mg
        assert int((mg.get("ec") or {}).get("assignment_uploads", 0)) > 0, mg
        print("W5_MTP_GPU_OK", json.dumps({
            "layer": mg.get("mtp_layer"),
            "sid": mg.get("sid"),
            "pools": mg.get("pools_source"),
            "committed": mtp.get("gpu_committed_forwards"),
            "shadow": mtp.get("gpu_shadow_forwards"),
            "ec_slots": (mg.get("ec") or {}).get("slots"),
            "events_live_snapshot": mg.get("gpu_events_live"),
            "cleanup_events_live": (d.get("cleanup", {})
                                    .get("gpu", {}).get("events_live")),
        }, ensure_ascii=False))
    elif mg is not None:
        print("W5_MTP_GPU_INFO: mtp_gpu block present with gpu_enabled="
              f"{mtp.get('gpu_enabled')}")

    # The MTP process runs the same W4 MoE path; predictor feedback must be
    # self-consistent (hits <= compared).  compared==0 is only tolerated if the
    # speculative path produced no MoE traffic at all (it always does here).
    pred = runtime.get("predictor", {})
    compared = _u(pred, "compared")
    hits = _u(pred, "hits")
    assert hits <= compared, (hits, compared)
    ec = runtime.get("expert_cache", {})
    assert _u(ec, "demand_hits") + _u(ec, "demand_loads") > 0
    print("W5_MTP_STATS_OK", json.dumps({
        "rounds": mtp.get("rounds"),
        "drafts_proposed": drafts,
        "drafts_accepted": accepted,
        "acceptance_rate": mtp.get("acceptance_rate"),
        "ids": mtp.get("ids"),
        "predictor_compared": compared,
        "predictor_hits": hits,
        "prefetch_loads": _u(ec, "prefetch_loads"),
        "prefetch_hits": _u(ec, "prefetch_hits"),
        "prediction_hits": d.get("expert", {}).get("cumulative", {}).get("prediction_hits"),
    }, ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: check_w5_stats.py normal.json [mtp.json] [expected_ids]")
    check_normal(sys.argv[1], sys.argv[3] if len(sys.argv) > 3 else None)
    if len(sys.argv) > 2:
        check_mtp(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
