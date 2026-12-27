#!/usr/bin/env python3
"""Assert W5 modular GPU chain evidence in engine stats JSON."""
import json
import sys


def fail(msg):
    print(f"FAIL: {msg}", file=sys.stderr)
    return 1


def check_normal(path: str) -> int:
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    chain = d.get("gpu_chain", {})
    runtime = d.get("runtime", {})
    expert = d.get("expert", {})
    qsa = d.get("qsa", {})
    rt_expert = runtime.get("expert_cache", {})
    predictor = runtime.get("predictor", {})
    page = runtime.get("page_cache", {})
    if chain.get("path") != "w5-modular-gpu-chain" or not chain.get("modular_chain"):
        return fail(f"missing modular chain marker: {chain.get('path')!r}")
    checks = [
        ("compute_ops", chain.get("compute_ops", 0), lambda x: x > 0),
        ("w1_matvec", chain.get("w1_matvec", 0), lambda x: x > 0),
        ("w2_attention", chain.get("w2_attention", 0), lambda x: x > 0),
        ("w3_gdn_steps", chain.get("w3_gdn_steps", 0), lambda x: x > 0),
        ("w4_expert_plans", chain.get("w4_expert_plans", 0), lambda x: x > 0),
        ("w4_expert_launches", chain.get("w4_expert_launches", 0), lambda x: x > 0),
        ("predictor_submits", chain.get("predictor_submits", 0), lambda x: x > 0),
        ("expert_demand_loads", rt_expert.get("demand_loads", 0), lambda x: x > 0),
        ("expert_evictions", rt_expert.get("evictions", 0), lambda x: x > 0),
        ("page_cache_present", 1 if page else 0, lambda x: x == 1),
        # F-FINAL-01/Major 5: the injected runtime path must use the W4 GPU
        # router and must not also run the retained CPU router/matvec path.
        ("cpu_matvec_calls", chain.get("cpu_matvec_calls", -1), lambda x: x == 0),
        ("gpu_matvec_calls", chain.get("gpu_matvec_calls", 0), lambda x: x > 0),
        # Major 6: legacy top-level fields are backfilled from live runtime/W2.
        ("expert_enabled", 1 if expert.get("enabled") is True else 0, lambda x: x == 1),
        ("expert_backend_w4", 1 if expert.get("backend") == "w4-expert-cache" else 0,
         lambda x: x == 1),
        ("qsa_queries", qsa.get("queries", 0), lambda x: x > 0),
        ("qsa_pools_available", qsa.get("pools_available", 0), lambda x: x > 0),
        ("qsa_cells_selected", qsa.get("cells_selected", 0), lambda x: x > 0),
        # Short 16-token contexts fit top_k_cells, so the GPU indexer uses its
        # dense fast path and legitimately reports zero sparse pool scores.
        ("qsa_dense_fast_queries", qsa.get("dense_fast_queries", 0), lambda x: x > 0),
        # Major 4: actual routing is fed back to the predictor and prefetch path.
        ("predictor_compared", predictor.get("compared", 0), lambda x: x > 0),
        ("predictor_hits", predictor.get("hits", 0), lambda x: x > 0),
        ("predictor_prefetch_loads", predictor.get("prefetch_loads", 0), lambda x: x > 0),
    ]
    for name, value, ok in checks:
        print(f"  {name}={value}")
        if not ok(value):
            return fail(name)
    if runtime.get("memory", {}).get("used_bytes", 0) <= 0:
        return fail("runtime memory used_bytes must be positive during run")
    print("PASS: normal W5 stats contain W1/W2/W3/W4/predictor/backfill evidence")
    return 0


def check_mtp(path: str, expected_ids: str) -> int:
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    mtp = d.get("mtp", {})
    runtime = d.get("runtime", {})
    page = runtime.get("page_cache", {})
    ids = " ".join(str(x) for x in mtp.get("ids", []))
    if ids != expected_ids:
        return fail(f"MTP ids mismatch:\n  got: {ids}\n  exp: {expected_ids}")
    if not mtp.get("enabled"):
        return fail("MTP stats disabled")
    if mtp.get("drafts_proposed", 0) <= 0 or mtp.get("drafts_accepted", 0) <= 0:
        return fail("MTP drafts were not proposed/accepted")
    if page.get("tentative_begins", 0) <= 0 or page.get("tentative_rollbacks", 0) <= 0:
        return fail(f"missing W4 tentative COW evidence: {page}")
    print(f"  mtp rounds={mtp.get('rounds')} proposed={mtp.get('drafts_proposed')} "
          f"accepted={mtp.get('drafts_accepted')} rate={mtp.get('acceptance_rate')}")
    print(f"  page_cache={page}")
    print("PASS: MTP ids match and W4 tentative COW transactions were exercised")
    return 0


def main(argv):
    if len(argv) < 2:
        return fail("usage: check_w5_stats.py normal.json [mtp.json expected_ids]")
    rc = check_normal(argv[1])
    if rc:
        return rc
    if len(argv) >= 4:
        rc = check_mtp(argv[2], argv[3])
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
