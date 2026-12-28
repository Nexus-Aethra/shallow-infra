#!/usr/bin/env python3
"""Numerical / behavioural checks for the MTP draft GPU adapter.

Two subcommands:

  align <ab_dir> [--min-cos 0.999] [--min-argmax-rate 0.95] [--max-abs 0.5]
      Validate the per-step GPU-shadow vs CPU-reference logits dump produced
      by ``SI_MTP_GPU=ab SI_MTP_GPU_DUMP_DIR=<ab_dir>`` (ab_steps.jsonl,
      optionally ab_summary.json).

  strict <mtp_stats.json> <expected_ids> [--expect-enabled 1]
         [--min-gpu-forwards 1] [--require-session-valid]
      Validate a real (non-shadow) GPU or CPU MTP run from
      ``--mtp-stats-out``: generated ids must equal the greedy reference and
      the W4 tentative COW transaction evidence must still be present.  With
      ``--expect-enabled 1`` the adapter must have stayed active and produced
      at least one GPU draft forward; the private ``mtp_gpu`` EC/PM telemetry
      block must be present, the session binding valid, and committed GPU
      forwards must be >0 with zero A/B shadow steps.  ``0`` validates the
      explicit CPU opt-out / auto fallback (``mtp_gpu`` is null).

  events <gpu.json> <cpu.json> [--tol N]
      Compare post-destroy ``cleanup.gpu.events_live`` (and the pre-destroy
      ``runtime.gpu.events_live``) between a GPU-MTP run and the matched
      ``SI_MTP_GPU=0`` control (both run with ``--gpu``).  A residual positive
      delta means the private MTP EC/PM leaked HIP events (W8-04).  W7-03 +
      W8-03 should drive the cleanup delta to ~0.

  slope <gpu_d1.json> [gpu_d2.json ...] [--tol N]
      Assert cleanup ``events_live`` does not grow with draft depth D: a
      per-draft-step event leak would make the D=4 count exceed D=1.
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


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _events_live(d, section):
    try:
        return int(d[section]["gpu"]["events_live"])
    except (KeyError, TypeError, ValueError):
        return None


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
                    "[--expect-enabled 1] [--min-gpu-forwards 1] "
                    "[--require-session-valid]")
    stats_path, expected_ids = argv[0], argv[1]
    expect_enabled = 1
    min_fwd = 1
    require_session_valid = "--require-session-valid" in argv
    if "--expect-enabled" in argv:
        expect_enabled = int(argv[argv.index("--expect-enabled") + 1])
    if "--min-gpu-forwards" in argv:
        min_fwd = int(argv[argv.index("--min-gpu-forwards") + 1])

    try:
        d = _load(stats_path)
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
    shadow = int(mtp.get("gpu_shadow_forwards", -1))
    committed = int(mtp.get("gpu_committed_forwards", -1))
    print(f"  gpu_enabled={enabled} gpu_forwards={fwd} "
          f"shadow={shadow} committed={committed}")
    if enabled != expect_enabled:
        return fail(f"gpu_enabled={enabled}, expected {expect_enabled}")
    if expect_enabled == 1 and fwd < min_fwd:
        return fail(f"gpu_forwards={fwd} < {min_fwd} (GPU MTP did not run)")

    # New schema fields must always be emitted by the current engine.
    if shadow < 0 or committed < 0:
        return fail("missing gpu_shadow_forwards/gpu_committed_forwards schema fields")

    mg = d.get("mtp_gpu")
    if expect_enabled == 1:
        if not isinstance(mg, dict):
            return fail("expected mtp_gpu stats object for an active GPU adapter")
        if committed <= 0:
            return fail(f"gpu_committed_forwards={committed} (no committed GPU draft)")
        if shadow != 0:
            return fail(f"strict GPU run must have 0 shadow steps, got {shadow}")
        if not mg.get("session_valid", False):
            return fail(f"mtp_gpu.session_valid=false: {mg.get('session_dead_reason')}")
        if int(mg.get("session_invalidations", 0)) != 0:
            return fail("unexpected session invalidation on a single-session run: "
                        f"{mg.get('session_invalidations')}")
        if require_session_valid and not mg.get("session_valid", False):
            return fail("--require-session-valid set but session invalid")
        ec = mg.get("ec") or {}
        pm = mg.get("pm") or {}
        if int(ec.get("assignment_uploads", 0)) <= 0:
            return fail("private MTP EC issued no assignment uploads")
        if int(ec.get("slots", 0)) <= 0 or int(ec.get("slot_bytes", 0)) <= 0:
            return fail("private MTP EC slot budget/bytes missing")
        print(f"  mtp_gpu: layer={mg.get('mtp_layer')} sid={mg.get('sid')} "
              f"pools={mg.get('pools_source')} cap={mg.get('pools_capacity')} "
              f"rebinds={mg.get('session_rebinds')}")
        print(f"  mtp_gpu.ec: slots={ec.get('slots')} slot_bytes={ec.get('slot_bytes')} "
              f"hits={ec.get('demand_hits')} loads={ec.get('demand_loads')} "
              f"assign_uploads={ec.get('assignment_uploads')} "
              f"slot_map_uploads={ec.get('slot_map_uploads')} "
              f"evictions={ec.get('evictions')}")
        print(f"  mtp_gpu.pm: cow_pages={pm.get('cow_pages')} "
              f"truncations={pm.get('truncations')} h2d={pm.get('h2d_bytes')} "
              f"d2h={pm.get('d2h_bytes')} block_table_uploads={pm.get('block_table_uploads')}")
        print(f"  mtp_gpu.gpu_events_live(snapshot)={mg.get('gpu_events_live')}")
    else:
        # CPU opt-out or auto fallback: the adapter is never created or is
        # deleted after replay, so the fragment is null.
        if mg is not None:
            print(f"  note: mtp_gpu fragment present with gpu_enabled=0: "
                  f"valid={mg.get('session_valid')}")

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


def check_events(argv):
    if len(argv) < 2:
        return fail("usage: events <gpu.json> <cpu.json> [--tol N]")
    gpu_path, cpu_path = argv[0], argv[1]
    tol = int(_parse_float(argv, "--tol", "64"))
    try:
        g, c = _load(gpu_path), _load(cpu_path)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        return fail(f"cannot read stats: {e}")

    print(f"  {'section':10s} {'gpu':>8s} {'cpu':>8s} {'delta':>8s}")
    bad = 0
    for section in ("runtime", "cleanup"):
        ge = _events_live(g, section)
        ce = _events_live(c, section)
        if ge is None or ce is None:
            print(f"  {section:10s} {'n/a':>8s} {'n/a':>8s} {'n/a':>8s}")
            continue
        delta = ge - ce
        print(f"  {section:10s} {ge:8d} {ce:8d} {delta:8d}")
        # The cleanup snapshot is taken after engine destroy (adapter release)
        # and poll; a positive delta there is a leaked private EC/PM event.
        if section == "cleanup" and delta > tol:
            print(f"FAIL: cleanup events_live gpu-cpu={delta} > tol {tol} "
                  "(private MTP EC/PM event leak?)", file=sys.stderr)
            bad = 1
        if section == "cleanup" and delta < -tol:
            print(f"WARN: cleanup events_live gpu-cpu={delta} < -{tol} "
                  "(gpu run has fewer events; check pairing)", file=sys.stderr)
    if bad == 0:
        print("PASS: no meaningful cleanup events_live delta (W8-04)")
    return bad


def check_slope(argv):
    tol = int(_parse_float(argv, "--tol", "64"))
    paths = []
    skip_next = False
    for a in argv:
        if skip_next:
            skip_next = False
            continue
        if a == "--tol":
            skip_next = True
            continue
        if a.startswith("--"):
            continue
        paths.append(a)
    if len(paths) < 2:
        return fail("usage: slope <gpu_d1.json> [gpu_d2.json ...] [--tol N]")
    vals = []
    for p in paths:
        try:
            d = _load(p)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            return fail(f"cannot read {p}: {e}")
        v = _events_live(d, "cleanup")
        if v is None:
            return fail(f"{p}: missing cleanup.gpu.events_live")
        vals.append((p.rsplit("/", 1)[-1], v))
    for name, v in vals:
        print(f"  {name:24s} cleanup_events_live={v}")
    spread = max(v for _, v in vals) - min(v for _, v in vals)
    print(f"  spread={spread} (tol {tol})")
    if spread > tol:
        print("FAIL: cleanup events_live grows across draft depth D "
              "(per-step event leak; W8-04)", file=sys.stderr)
        return 1
    print("PASS: events_live is flat across D (no per-draft-step leak)")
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
    if cmd == "events":
        return check_events(rest)
    if cmd == "slope":
        return check_slope(rest)
    return fail(f"unknown subcommand {cmd!r} (expected align|strict|events|slope)")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
