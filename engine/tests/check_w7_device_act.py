#!/usr/bin/env python3
"""W7-01 Stage-3 P2 regression gate for SI_W7_DEVICE_ACT=1.

Compares a default (flag-off) 16-token GPU run against a device-activation run
of the SAME binary/model/prompt and asserts:

  * generated ids and decoded text are byte-identical (correctness parity);
  * expert scheduling counters are unchanged (the HC residency path must not
    alter routing / prefetch / eviction decisions);
  * sync-pipeline invariants hold (boundary_syncs==tokens, zero wait
    fallbacks, reason buckets partition host_syncs, event pool healthy);
  * the device path strictly removes host boundaries / host syncs and does not
    increase H2D/D2H traffic;
  * the device_activation telemetry flag is false/true as requested.

Usage:
  check_w7_device_act.py DEF.json DEV.json DEF.err DEV.err DEF.out DEV.out [EXPECTED_IDS]
"""
import json
import re
import sys

# GPU_SYNC_REASON_* order in gpu_sync_pipeline.hpp.
R_OTHER, R_CHAIN, R_TOKEN, R_MOE, R_DEMAND, R_INIT, R_TEARDOWN, R_COPY = range(8)

SCHED_KEYS = [
    "demand_hits", "demand_loads", "demand_hit_rate",
    "prefetch_hits", "prefetch_loads", "prefetch_hit_rate",
    "prediction_hits", "prediction_resident_rate", "prefetch_dropped",
    "evictions", "evicted_next_predicted", "slot_map_uploads",
    "assignment_uploads", "h2d_bytes",
]


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def u(d, *path, default=0):
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    try:
        return int(cur)
    except (TypeError, ValueError):
        return default


def ids_from_err(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.search(r"generated ids:\s*([0-9 ]+)", line)
            if m:
                return m.group(1).strip()
    return None


def text_of(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read().strip()


def main(argv):
    if len(argv) < 7:
        print(__doc__)
        return 2
    defj, devj, deferr, deverr, defout, devout = argv[1:7]
    expected_ids = argv[7] if len(argv) > 7 else None

    d = load(defj)
    v = load(devj)

    # ---- ids / text parity -------------------------------------------------
    ids_d = ids_from_err(deferr)
    ids_v = ids_from_err(deverr)
    assert ids_d and ids_v, (f"missing generated ids: def={ids_d!r} dev={ids_v!r}")
    assert ids_d == ids_v, f"ids differ:\n def={ids_d}\n dev={ids_v}"
    if expected_ids:
        assert ids_d == expected_ids, f"ids != baseline: {ids_d}"
    txt_d, txt_v = text_of(defout), text_of(devout)
    assert txt_d == txt_v, f"decoded text differs:\n{txt_d!r}\n{txt_v!r}"

    # ---- sync-pipeline invariants -----------------------------------------
    def check_invariants(tag, j, want_dev):
        sp = j["gpu_chain"]["sync_pipeline"]
        gpu = j["runtime"]["gpu"]
        assert sp.get("enabled") is True, (tag, sp)
        assert sp.get("device_activation") is want_dev, (tag, sp.get("device_activation"))
        tokens = u(sp, "tokens")
        assert tokens > 0 and u(sp, "generation") == tokens, (tag, sp)
        assert u(sp, "boundary_syncs") == tokens, (tag, sp)
        assert u(sp, "wait_fallbacks") == 0, (tag, sp)
        assert u(sp, "compute_waits") > 0, (tag, sp)
        reasons = sp.get("host_sync_reasons")
        assert isinstance(reasons, list) and len(reasons) == 8, (tag, reasons)
        assert sum(int(x) for x in reasons) == u(gpu, "host_syncs"), (tag, reasons, u(gpu, "host_syncs"))
        assert u(sp, "event_pool_free") <= 4096, (tag, sp)
        assert u(sp, "event_pool_reused") > 0, (tag, sp)
        assert u(gpu, "events_live") < 5000, (tag, u(gpu, "events_live"))
        assert u(j, "runtime", "memory", "alloc_calls") >= 0
        return sp, gpu, reasons

    sp_d, g_d, r_d = check_invariants("default", d, False)
    sp_v, g_v, r_v = check_invariants("device-act", v, True)

    # ---- strict boundary / sync reduction --------------------------------
    hs_d, hs_v = u(g_d, "host_syncs"), u(g_v, "host_syncs")
    hb_d = u(d, "gpu_chain", "host_boundaries")
    hb_v = u(v, "gpu_chain", "host_boundaries")
    assert hs_v < hs_d, f"host_syncs not reduced: {hs_d} -> {hs_v}"
    assert hb_v < hb_d, f"host_boundaries not reduced: {hb_d} -> {hb_v}"
    assert r_v[R_CHAIN] < r_d[R_CHAIN], (r_d, r_v)
    # The token boundary is preserved (exactly one per forward).
    assert r_v[R_TOKEN] == r_d[R_TOKEN] == u(sp_v, "tokens"), (r_d, r_v, sp_v)

    # ---- expert scheduling parity (routing / prefetch / eviction) ---------
    ec_d = d["expert"]["cumulative"]
    ec_v = v["expert"]["cumulative"]
    for k in SCHED_KEYS:
        assert ec_d.get(k) == ec_v.get(k), (
            f"expert schedule counter changed for {k}: {ec_d.get(k)} -> {ec_v.get(k)}")

    # ---- traffic non-increase ---------------------------------------------
    for key in ("h2d_bytes", "d2h_bytes", "copy_ops"):
        assert u(g_v, key) <= u(g_d, key), (key, u(g_d, key), u(g_v, key))

    # ---- report ------------------------------------------------------------
    print("DEVICE_ACT_OK")
    print(json.dumps({
        "ids": ids_v,
        "text": txt_v[:100],
        "host_syncs": [hs_d, hs_v],
        "host_syncs_per_fwd": [round(hs_d / u(sp_d, "tokens"), 2),
                               round(hs_v / u(sp_v, "tokens"), 2)],
        "host_boundaries": [hb_d, hb_v],
        "chain_reason": [r_d[R_CHAIN], r_v[R_CHAIN]],
        "token_reason": r_v[R_TOKEN],
        "demand_reason": [r_d[R_DEMAND], r_v[R_DEMAND]],
        "other_reason": [r_d[R_OTHER], r_v[R_OTHER]],
        "h2d_bytes": [u(g_d, "h2d_bytes"), u(g_v, "h2d_bytes")],
        "d2h_bytes": [u(g_d, "d2h_bytes"), u(g_v, "d2h_bytes")],
        "copy_ops": [u(g_d, "copy_ops"), u(g_v, "copy_ops")],
        "expert_schedule_parity": True,
        "events_live": [u(g_d, "events_live"), u(g_v, "events_live")],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
