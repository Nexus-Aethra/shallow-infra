#!/usr/bin/env python3
"""Numerical / behavioural checks for the MTP draft GPU adapter.

Two subcommands:

  align <ab_dir> [--min-cos 0.999] [--min-argmax-rate 0.95] [--max-abs 0.5]
      Validate the per-step GPU-shadow vs CPU-reference logits dump produced
      by ``SI_MTP_GPU=ab SI_MTP_GPU_DUMP_DIR=<ab_dir>`` (ab_steps.jsonl,
      optionally ab_summary.json).

  strict <mtp_stats.json> <expected_ids> [--expect-enabled 1]
         [--min-gpu-forwards 1]
      Validate a real (non-shadow) GPU or CPU MTP run from
      ``--mtp-stats-out``: generated ids must equal the greedy reference and
      the W4 tentative COW transaction evidence must still be present.  With
      ``--expect-enabled 1`` the adapter must have stayed active and produced
      at least one GPU draft forward; ``0`` validates the explicit CPU opt-out.

The thresholds are deliberately loose sanity bounds for Q4_K/Q5_K GEMV and
grouped-MoE accumulation-order differences on gfx906; the measured alignment
for the fixed Qwen4 prompt is far tighter (worst max_abs ~2e-5, cos ~1.0).
"""

import json
import math
import sys


def fail(msg):
    print(f"FAIL: {msg}", file=sys.stderr)
    return 1


def _parse_float(argv, flag, default):
    if flag in argv:
        i = argv.index(flag)
        try:
            return float(argv[i + 1])
        except (IndexError, ValueError):
            return fail(f"bad value for {flag}")
    return default


def check_align(argv):
    if not argv:
        return fail("usage: align <ab_dir> [--min-cos ..] [--min-argmax-rate ..] "
                    "[--max-abs ..]")
    ab_dir = argv[0]
    min_cos = float(_parse_float(argv, "--min-cos", 0.999))
    min_argmax = float(_parse_float(argv, "--min-argmax-rate", 0.95))
    max_abs_bound = float(_parse_float(argv, "--max-abs", 0.5))

    jsonl = f"{ab_dir}/ab_steps.jsonl"
    try:
        rows = []
        with open(jsonl, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    except FileNotFoundError:
        return fail(f"missing {jsonl} (run with SI_MTP_GPU=ab and DUMP_DIR)")
    except json.JSONDecodeError as e:
        return fail(f"corrupt {jsonl}: {e}")

    if not rows:
        return fail(f"{jsonl} has no step records")

    n = len(rows)
    bad_finite = 0
    worst_cos = 1.0
    worst_abs = 0.0
    worst_rel = 0.0
    argmax_match = 0
    for r in rows:
        for key in ("cos", "max_abs", "max_rel", "mean_abs"):
            v = r.get(key)
            if v is None or not math.isfinite(v):
                bad_finite += 1
        cos = float(r.get("cos", 0.0))
        ma = float(r.get("max_abs", math.inf))
        mr = float(r.get("max_rel", math.inf))
        worst_cos = min(worst_cos, cos)
        worst_abs = max(worst_abs, ma)
        worst_rel = max(worst_rel, mr)
        if r.get("argmax_match"):
            argmax_match += 1

    rate = argmax_match / n
    print(f"  ab_steps={n}")
    print(f"  worst_cos={worst_cos:.8f} (>= {min_cos})")
    print(f"  worst_max_abs={worst_abs:.6e} (<= {max_abs_bound})")
    print(f"  worst_max_rel={worst_rel:.6e}")
    print(f"  argmax_match={argmax_match}/{n} = {rate:.4f} (>= {min_argmax})")

    rc = 0
    if bad_finite:
        print(f"FAIL: {bad_finite} non-finite metric fields", file=sys.stderr)
        rc = 1
    if worst_cos < min_cos:
        print("FAIL: cosine below threshold (GPU/CPU logits diverge)", file=sys.stderr)
        rc = 1
    if worst_abs > max_abs_bound:
        print("FAIL: max_abs above threshold", file=sys.stderr)
        rc = 1
    if rate < min_argmax:
        print("FAIL: argmax agreement rate below threshold", file=sys.stderr)
        rc = 1

    # Cross-check the optional summary written by the adapter destructor.
    try:
        with open(f"{ab_dir}/ab_summary.json", encoding="utf-8") as f:
            summ = json.load(f)
        if int(summ.get("steps", -1)) != n:
            print(f"FAIL: summary steps={summ.get('steps')} != jsonl {n}",
                  file=sys.stderr)
            rc = 1
        if abs(float(summ.get("worst_cos", -1.0)) - worst_cos) > 1e-6:
            print("FAIL: summary worst_cos does not match jsonl", file=sys.stderr)
            rc = 1
        if int(summ.get("argmax_mismatch", -1)) != (n - argmax_match):
            print("FAIL: summary argmax_mismatch does not match jsonl",
                  file=sys.stderr)
            rc = 1
        print(f"  summary OK: {summ}")
    except FileNotFoundError:
        print("  (no ab_summary.json; jsonl-only check)")

    if rc == 0:
        print("PASS: MTP GPU shadow logits align with CPU reference")
    return rc


def check_strict(argv):
    if len(argv) < 2:
        return fail("usage: strict <mtp_stats.json> <expected_ids> "
                    "[--expect-enabled 1] [--min-gpu-forwards 1]")
    stats_path, expected_ids = argv[0], argv[1]
    expect_enabled = 1
    min_fwd = 1
    if "--expect-enabled" in argv:
        expect_enabled = int(argv[argv.index("--expect-enabled") + 1])
    if "--min-gpu-forwards" in argv:
        min_fwd = int(argv[argv.index("--min-gpu-forwards") + 1])

    try:
        with open(stats_path, encoding="utf-8") as f:
            d = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        return fail(f"cannot read {stats_path}: {e}")

    mtp = d.get("mtp", {})
    runtime = d.get("runtime", {})
    page = runtime.get("page_cache", {})

    ids = " ".join(str(x) for x in mtp.get("ids", []))
    if ids != expected_ids:
        return fail(f"MTP ids mismatch:\n  got: {ids}\n  exp: {expected_ids}")
    print(f"  ids OK: {ids}")

    enabled = int(mtp.get("gpu_enabled", 0))
    fwd = int(mtp.get("gpu_forwards", 0))
    print(f"  gpu_enabled={enabled} gpu_forwards={fwd}")
    if enabled != expect_enabled:
        return fail(f"gpu_enabled={enabled}, expected {expect_enabled}")
    if expect_enabled == 1 and fwd < min_fwd:
        return fail(f"gpu_forwards={fwd} < {min_fwd} (GPU MTP did not run)")

    if not mtp.get("enabled"):
        return fail("MTP stats disabled")
    if int(mtp.get("drafts_proposed", 0)) <= 0 or \
            int(mtp.get("drafts_accepted", 0)) <= 0:
        return fail("MTP drafts were not proposed/accepted")
    begins = int(page.get("tentative_begins", 0))
    rollbacks = int(page.get("tentative_rollbacks", 0))
    print(f"  rounds={mtp.get('rounds')} proposed={mtp.get('drafts_proposed')} "
          f"accepted={mtp.get('drafts_accepted')} "
          f"rate={mtp.get('acceptance_rate')}")
    print(f"  tentative_begins={begins} tentative_rollbacks={rollbacks}")
    if begins <= 0 or rollbacks <= 0:
        return fail("missing W4 tentative COW begin/rollback evidence")

    print("PASS: strict MTP run matches reference ids and preserves W4 COW "
          "semantics")
    return 0


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "align":
        return check_align(rest)
    if cmd == "strict":
        return check_strict(rest)
    return fail(f"unknown subcommand {cmd!r} (expected align|strict)")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
