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
