#!/usr/bin/env python3
"""Stage-3 true-async static blocker checker (D-line audit tool, read-only).

Scans a candidate worktree's engine sources for the host-blocking chain that
makes the current ~2.5 TPS decode a fake-async artifact:

  ASYNC-001 P0  issueExpertLoad(demand=true) host eventSync + broker.poll
                inside the demand branch (expert_slot_pool.cpp).
  ASYNC-002 P0  evictSlot host-drains the compute fence with eventSync/poll
                for same-slot reload (expert_cache.cpp).
  ASYNC-003 P1  synchronous GPU boundary calls in per-layer modules
                (qwen4_moe/hc/gdn/qsa/ple): *_sync / gpu_d2h_sync /
                gpu_h2d_sync / gpu_event_sync.  Inventory; the runtime async
                gate decides whether these remain in the decode hot path.
  ASYNC-004 P1  host-probs predictor path (submitHostProbs) and/or the
                TopKArgmaxPredictor fake predictor instantiation.
  ASYNC-005 P2  per-layer cache->poll / broker poll in the MoE planning path
                (non-blocking query today, but a host boundary per layer;
                token-boundary batched drain is the allowed shape).
  ASYNC-006 P2  direct HIP/CUDA/device synchronize calls outside the gpu_*
                wrapper layer.
  ASYNC-007 P2  remaining eventSync/broker.poll sites inside the expert
                pool/cache subsystem (waitForCompute fallback, slot-map
                upload drain, assignment growth, poll API) that need
                decode-hot-path reconciliation.
  ASYNC-008 P1  MTP GPU adapter (qwen4_mtp_gpu*.cpp) host-blocking boundaries
                on the per-draft-step hot path (qsa_gpu/moe_gpu/run):
                gpu_event/compute/h2d/d2h sync, waitForCompute, waitCopies.
                Stage-3 true-async TODO; opt-in SI_MTP_GPU=1 only.
  ASYNC-009 P2  MTP GPU adapter teardown/init/rollback drains (release(),
                allocZero(), truncate_to()) — not per-step hot path;
                inventoried separately so they are not mistaken for a
                decode blocker.

The checker is intentionally conservative and heuristic: findings are audit
evidence (file:line + snippet), not a compiler proof.  Reviewers may suppress
individual findings through an allowlist JSON with a mandatory reason/owner.

Usage:
  python3 check_async_blocking.py --repo /path/to/worktree \
      [--allowlist allowlist.json] [--json-out f.json] [--md-out f.md]

Exit code is 0 after a successful scan regardless of verdict; use the JSON
"verdict" field (BLOCKED / INVENTORY / CLEAN).  Usage/IO errors exit 2.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import subprocess
import sys
from pathlib import Path

SCHEMA = "shallow-infra-async-static/v1"

# Per-layer modules that implement one transformer layer's activation chain.
LAYER_MODULES = [
    "qwen4_moe.cpp",
    "qwen4_hc.cpp",
    "qwen4_gdn.cpp",
    "qwen4_qsa.cpp",
    "qwen4_ple.cpp",
]
# Files allowed to contain the generic GPU wrapper implementation itself.
WRAPPER_FILES = {"gpu_hip.cpp", "gpu.hpp"}
SCAN_EXTS = {".cpp", ".hpp", ".h", ".cu", ".cuh", ".cc"}
EXCLUDE_DIR_PARTS = {"build", "tests", "__pycache__", ".git", "cmake-build-debug", "out"}

SYNC_CALL_RE = re.compile(
    r"\b(gpu_compute_sync|gpu_copy_sync|gpu_event_sync|gpu_h2d_sync|gpu_d2h_sync|gpu_d2d_sync)\s*\("
)
DIRECT_SYNC_RE = re.compile(
    r"\b(hipEventSynchronize|hipStreamSynchronize|hipDeviceSynchronize|"
    r"cudaEventSynchronize|cudaStreamSynchronize|cudaDeviceSynchronize)\s*\("
)
EVENT_SYNC_RE = re.compile(r"\beventSync\s*\(")
POLL_RE = re.compile(r"\.poll\s*\(|->poll\s*\(")
SUBMIT_PROBS_RE = re.compile(r"\bsubmitHostProbs\s*\(")
TOPK_RE = re.compile(r"\bTopKArgmaxPredictor\b")
CACHE_POLL_RE = re.compile(r"cache->poll\s*\(|cache\.poll\s*\(")

RULE_META = {
    "ASYNC-001": {"severity": "P0", "title": "demand 加载路径内 host eventSync + poll（每次 miss 阻塞宿主）"},
    "ASYNC-002": {"severity": "P0", "title": "evictSlot 宿主排空 compute fence（同槽复用阻塞）"},
    "ASYNC-003": {"severity": "P1", "title": "逐层同步 GPU 边界（D2H/compute/H2D/event sync）"},
    "ASYNC-004": {"severity": "P1", "title": "host probs 预测器 / TopKArgmax 假异步预测器"},
    "ASYNC-005": {"severity": "P2", "title": "逐层 poll 宿主边界（应改为 token 边界批量 drain）"},
    "ASYNC-006": {"severity": "P2", "title": "绕过 gpu_* 封装的直接设备/流/event 同步"},
    "ASYNC-007": {"severity": "P2", "title": "expert pool/cache 内其余 eventSync/poll 宿主边界（需逐点确认热路径）"},
    "ASYNC-008": {"severity": "P1", "title": "MTP GPU adapter 逐 draft step 热路径宿主同步（阶段 3 待办，opt-in）"},
    "ASYNC-009": {"severity": "P2", "title": "MTP GPU adapter teardown/init/rollback 排空（非热路径，仅清点）"},
}

# MTP GPU adapter files (C line, gpu/mtp-gpu); matched by file name prefix so
# the rule stays dormant on trees without the adapter (e.g. frozen a7c2).
MTP_ADAPTER_NAME_RE = re.compile(r"^qwen4_mtp_gpu.*\.(cpp|hpp|h|cu|cuh|cc)$")
MTP_HOST_SYNC_RE = re.compile(
    r"\b(gpu_event_sync|gpu_compute_sync|gpu_copy_sync|gpu_h2d_sync|gpu_d2h_sync|"
    r"gpu_d2d_sync|waitForCompute|waitCopies|computeSync|copySync)\s*\("
)
MTP_TEARDOWN_METHODS = {"release", "allocZero", "truncate_to"}
# Control-flow / wrapper names that must never be reported as enclosing method.
_NON_METHOD_NAMES = {
    "if", "for", "while", "switch", "catch", "return", "sizeof",
    "gpu_event_sync", "gpu_compute_sync", "gpu_copy_sync", "gpu_h2d_sync",
    "gpu_d2h_sync", "gpu_d2d_sync", "waitForCompute", "waitCopies",
    "computeSync", "copySync", "eventSync", "poll",
}


def enclosing_method(clean_lines, idx, max_back=200):
    """Best-effort enclosing Class::method name for a call at 1-based idx."""
    for j in range(idx - 1, max(0, idx - max_back), -1):
        s = clean_lines[j - 1].strip()
        # Skip call/statement lines; only definition headers can name the
        # enclosing method (throw std::runtime_error(...) has "::" but is
        # not a definition).
        if "throw " in s or s.endswith(";"):
            continue
        m = re.search(r"([A-Za-z_]\w*(?:::[A-Za-z_~]\w*)?)\s*\(", s)
        if not m:
            continue
        qualified = m.group(1)
        name = qualified.split("::")[-1]
        if name in _NON_METHOD_NAMES:
            continue
        definition_like = (
            "::" in qualified or "~" in qualified
            or s.endswith("{")
            or (j < len(clean_lines) and clean_lines[j].strip().startswith("{"))
        )
        if definition_like:
            return name
    return ""


def strip_comments(text: str) -> str:
    """Replace comments with spaces preserving line count and newlines."""
    out = []
    i, n = 0, len(text)
    in_block = False
    in_str = None
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_block:
            if c == "*" and nxt == "/":
                out.append("  ")
                i += 2
                in_block = False
            else:
                out.append("\n" if c == "\n" else " ")
                i += 1
            continue
        if in_str:
            if c == "\\" and i + 1 < n:
                out.append("  ")
                i += 2
                continue
            if c == in_str:
                in_str = None
            out.append("\n" if c == "\n" else " ")
            i += 1
            continue
        if c in ('"', "'"):
            in_str = c
            out.append(" ")
            i += 1
            continue
        if c == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if c == "/" and nxt == "*":
            out.append("  ")
            i += 2
            in_block = True
            continue
        out.append(c)
        i += 1
    return "".join(out)


def find_function_body(lines, start_idx, open_ch="{", close_ch="}"):
    """Given line index at/inside a signature, return (body_start_line, body_end_line)
    1-based inclusive line numbers of the first balanced brace block, or None."""
    depth = 0
    started = False
    start_line = None
    for li in range(start_idx, len(lines)):
        for ch in lines[li]:
            if ch == open_ch:
                if not started:
                    started = True
                    start_line = li + 1
                depth += 1
            elif ch == close_ch and started:
                depth -= 1
                if depth == 0:
                    return start_line, li + 1
    return None


def find_matching_block(lines, header_regex, search_from=0):
    """Find a line matching header_regex; return (match_line_idx, body_start, body_end)."""
    rx = re.compile(header_regex)
    for i in range(search_from, len(lines)):
        if rx.search(lines[i]):
            body = find_function_body(lines, i)
            if body:
                return i, body[0], body[1]
    return None


def relpath(repo: Path, p: Path) -> str:
    try:
        return str(p.relative_to(repo)).replace("\\", "/")
    except ValueError:
        return str(p)


def snippet(lines, lo, hi, max_lines=6):
    lo = max(1, lo)
    hi = min(len(lines), hi)
    if hi - lo + 1 > max_lines:
        hi = lo + max_lines - 1
    return "\n".join(f"{n}: {lines[n - 1].rstrip()}" for n in range(lo, hi + 1))


def load_allowlist(path: Path | None):
    if not path:
        return []
    data = json.loads(path.read_text())
    entries = data.get("allow", data if isinstance(data, list) else [])
    for e in entries:
        if not e.get("rule") or not e.get("file") or not e.get("reason"):
            raise ValueError(f"allowlist entry missing rule/file/reason: {e}")
    return entries


def is_allowlisted(finding, entries):
    for e in entries:
        if e.get("rule") != finding["id"]:
            continue
        if e.get("file") != finding["file"]:
            continue
        if e.get("line") is not None and int(e["line"]) != finding["line"]:
            continue
        if e.get("symbol") and e["symbol"] != finding.get("symbol"):
            continue
        return e
    return None


def boundary_for(rel: str, line_text: str, window: str) -> str:
    low = (line_text + "\n" + window).lower()
    if "map_event" in low or "assign_event" in low or "slotmap" in low:
        return "slotmap_assign_event_sync"
    if "moe_x_dev" in low:
        return "moe_activation_h2d"
    if "moe_out_dev" in low:
        return "moe_output_d2h"
    if "grouped moe compute" in low or ("moe" in low and "compute_sync" in low):
        return "moe_compute_sync"
    if "probs.data" in low or "experts.data" in low or "weights.data" in low:
        return "router_d2h"
    if "shared" in low:
        return "shared_expert_boundary"
    stem = Path(rel).stem.replace("qwen4_", "")
    m = SYNC_CALL_RE.search(line_text)
    kind = m.group(1) if m else "sync"
    return f"{stem}_{kind.replace('gpu_', '')}"


def scan_repo(repo: Path, allowlist):
    findings = []
    inventory = {"layer_sync_callsites": 0, "by_file": {}, "by_boundary": {}}
    scan_root = repo / "engine"
    if not scan_root.is_dir():
        scan_root = repo  # allow scanning a tree whose root is the engine dir

    source_files = []
    for p in sorted(scan_root.rglob("*")):
        if not p.is_file() or p.suffix not in SCAN_EXTS:
            continue
        if any(part in EXCLUDE_DIR_PARTS for part in p.relative_to(scan_root).parts):
            continue
        source_files.append(p)

    def add(rule, path, line, *, symbol="", end_line=None, boundary="",
            evidence_lines=None, extra_snippet=None):
        raw = path.read_text(errors="replace")
        raw_lines = raw.splitlines()
        clean = strip_comments(raw)
        clean_lines = clean.splitlines()
        if extra_snippet:
            snip = extra_snippet
        elif evidence_lines:
            snip = snippet(raw_lines, min(evidence_lines), max(evidence_lines))
        else:
            snip = snippet(raw_lines, line, (end_line or line))
        f = {
            "id": rule,
            "severity": RULE_META[rule]["severity"],
            "title": RULE_META[rule]["title"],
            "file": relpath(repo, path),
            "line": line,
            "end_line": end_line or line,
            "symbol": symbol,
            "boundary": boundary,
            "snippet": snip,
            "evidence_lines": evidence_lines or [line],
        }
        al = is_allowlisted(f, allowlist)
        f["allowlisted"] = bool(al)
        f["allowlist_reason"] = al.get("reason") if al else None
        f["allowlist_owner"] = al.get("owner") if al else None
        findings.append(f)
        return f

    # Lines already attributed to P0 rules, so ASYNC-007 does not duplicate.
    covered = {}

    def mark_covered(path, lines):
        covered.setdefault(relpath(repo, path), set()).update(lines)

    # ---- ASYNC-001a: issueExpertLoad demand branch ------------------------
    # C2 pure split (PR #4 head 2fbe23e) moved ExpertCache methods out of the
    # monolithic expert_slot_pool.cpp into expert_slot_pool_load.cpp /
    # expert_slot_map.cpp / expert_assignment.cpp / expert_slot_stats.cpp.
    # Scan every pool module so a file split cannot silently drop findings;
    # on pre-split trees glob yields only expert_slot_pool.cpp (same order).
    pool_files = sorted(scan_root.glob("expert_slot_pool*.cpp"))
    for _extra_name in ("expert_slot_map.cpp", "expert_assignment.cpp",
                        "expert_slot_stats.cpp"):
        _extra = scan_root / _extra_name
        if _extra.exists() and _extra not in pool_files:
            pool_files.append(_extra)
    for pool in pool_files:
        if not pool.exists():
            continue
        raw = pool.read_text(errors="replace")
        clean_lines = strip_comments(raw).splitlines()
        hit = find_matching_block(clean_lines, r"\bExpertCache::issueExpertLoad\s*\(")
        if hit:
            mi, bs, be = hit
            # Prefer the `if (demand)` sub-block.
            demand_lo = demand_hi = None
            for li in range(bs - 1, be):
                if re.search(r"\bif\s*\(\s*demand\s*\)", clean_lines[li]):
                    body = find_function_body(clean_lines, li)
                    if body:
                        demand_lo, demand_hi = body
                        break
            scan_lo, scan_hi = (demand_lo, demand_hi) if demand_lo else (bs, be)
            ev_lines = [n for n in range(scan_lo, scan_hi + 1)
                        if EVENT_SYNC_RE.search(clean_lines[n - 1])]
            poll_lines = [n for n in range(scan_lo, scan_hi + 1)
                          if POLL_RE.search(clean_lines[n - 1])]
            if ev_lines or poll_lines:
                ev = sorted(set(ev_lines + poll_lines))
                add("ASYNC-001", pool, ev_lines[0] if ev_lines else poll_lines[0],
                    symbol="ExpertCache::issueExpertLoad(demand=true)",
                    end_line=poll_lines[-1] if poll_lines else ev_lines[-1],
                    boundary="expert_demand_load", evidence_lines=ev)
                mark_covered(pool, ev)

    # ---- ASYNC-002: evictSlot host drain (computed first to reserve range) -
    cache = scan_root / "expert_cache.cpp"
    evict_range = None
    if cache.exists():
        raw = cache.read_text(errors="replace")
        clean_lines = strip_comments(raw).splitlines()
        hit = find_matching_block(clean_lines, r"\bauto\s+evictSlot\s*=\s*\[")
        if not hit:
            hit = find_matching_block(clean_lines, r"\bevictSlot\s*\(")
        if hit:
            _, bs, be = hit
            evict_range = (bs, be)
            ev_lines = [n for n in range(bs, be + 1)
                        if EVENT_SYNC_RE.search(clean_lines[n - 1])]
            poll_lines = [n for n in range(bs, be + 1)
                          if POLL_RE.search(clean_lines[n - 1])]
            if ev_lines:
                ev = sorted(set(ev_lines + poll_lines))
                add("ASYNC-002", cache, ev_lines[0],
                    symbol="evictSlot", end_line=poll_lines[-1] if poll_lines else ev_lines[-1],
                    boundary="expert_evict_slot_reuse", evidence_lines=ev)
                mark_covered(cache, ev)

    # ---- ASYNC-001b: planLayer demand-pin Loading drain (expert_cache.cpp) -
    # The demand-pin loop in planLayer host-drains a Loading slot with
    # eventSync+poll (distinct from the evictSlot lambda above).
    if cache.exists():
        raw = cache.read_text(errors="replace")
        clean_lines = strip_comments(raw).splitlines()
        hit = find_matching_block(clean_lines, r"\bExpertCache::planLayer\s*\(")
        if hit:
            _, bs, be = hit
            def in_evict(n):
                return evict_range and evict_range[0] <= n <= evict_range[1]
            ev_lines = [n for n in range(bs, be + 1)
                        if EVENT_SYNC_RE.search(clean_lines[n - 1]) and not in_evict(n)]
            # Pair each remaining eventSync with a poll within +-6 lines.
            for el in ev_lines:
                near_poll = [n for n in range(max(bs, el - 6), min(be, el + 6) + 1)
                             if POLL_RE.search(clean_lines[n - 1]) and not in_evict(n)]
                if near_poll:
                    ev = sorted(set([el] + near_poll))
                    add("ASYNC-001", cache, el,
                        symbol="ExpertCache::planLayer demand-pin Loading drain",
                        end_line=max(near_poll), boundary="expert_demand_load",
                        evidence_lines=ev)
                    mark_covered(cache, ev)

    # ---- ASYNC-007: remaining expert subsystem eventSync/poll --------------
    def enclosing_symbol(clean_lines, idx):
        # Prefer a Class::method definition signature (may span a few lines).
        for j in range(idx - 1, max(0, idx - 120), -1):
            m = re.search(r"([A-Za-z_]\w*(?:::[A-Za-z_]\w*)+)\s*\(", clean_lines[j - 1])
            if m and not m.group(1).startswith(("std::", "cuda", "hip")):
                return m.group(1)
        for j in range(idx - 1, max(0, idx - 40), -1):
            m = re.search(r"auto\s+(\w+)\s*=\s*\[", clean_lines[j - 1])
            if m:
                return m.group(1)
        return ""

    for p in pool_files + [cache]:
        if not p.exists():
            continue
        rel = relpath(repo, p)
        clean_lines = strip_comments(p.read_text(errors="replace")).splitlines()
        covered_set = covered.get(rel, set())
        for i, cl in enumerate(clean_lines, start=1):
            if i in covered_set:
                continue
            if EVENT_SYNC_RE.search(cl) or POLL_RE.search(cl):
                kind = "eventSync" if EVENT_SYNC_RE.search(cl) else "broker.poll"
                add("ASYNC-007", p, i, symbol=enclosing_symbol(clean_lines, i),
                    boundary=f"expert_subsystem_{kind}")

    # ---- ASYNC-003: per-layer synchronous GPU boundaries -----------------
    for rel_name in LAYER_MODULES:
        p = scan_root / rel_name
        if not p.exists():
            continue
        raw = p.read_text(errors="replace")
        lines = raw.splitlines()
        clean_lines = strip_comments(raw).splitlines()
        for i, cl in enumerate(clean_lines, start=1):
            m = SYNC_CALL_RE.search(cl)
            if not m:
                continue
            window = "\n".join(lines[max(0, i - 4):min(len(lines), i + 2)])
            bnd = boundary_for(rel_name, lines[i - 1], window)
            inventory["layer_sync_callsites"] += 1
            inventory["by_file"][rel_name] = inventory["by_file"].get(rel_name, 0) + 1
            inventory["by_boundary"][bnd] = inventory["by_boundary"].get(bnd, 0) + 1
            add("ASYNC-003", p, i, symbol=m.group(1), boundary=bnd)

    # ---- ASYNC-008/009: MTP GPU adapter host boundaries --------------------
    # The adapter is opt-in (SI_MTP_GPU=cpu default) and lives in separate
    # qwen4_mtp_gpu*.cpp translation units, so ASYNC-003's LAYER_MODULES list
    # does not cover it.  Hot per-draft-step sites are P1 (ASYNC-008);
    # release/allocZero/truncate drains are P2 inventory (ASYNC-009).
    mtp_hot = mtp_teardown = 0
    for p in source_files:
        if not MTP_ADAPTER_NAME_RE.match(p.name):
            continue
        raw = p.read_text(errors="replace")
        clean_lines = strip_comments(raw).splitlines()
        for i, cl in enumerate(clean_lines, start=1):
            m = MTP_HOST_SYNC_RE.search(cl)
            if not m:
                continue
            # Virtual override forwarders (e.g. MtpGpuCopyBackend::copySync
            # { return inner_->copySync(); }) are pass-through declarations,
            # not adapter call sites; the inner backend is audited elsewhere.
            if "override" in cl:
                continue
            sym = enclosing_method(clean_lines, i) or m.group(1)
            teardown = sym in MTP_TEARDOWN_METHODS or sym.startswith("~")
            if teardown:
                mtp_teardown += 1
                add("ASYNC-009", p, i, symbol=sym,
                    boundary="mtp_adapter_teardown_init_rollback",
                    evidence_lines=[i])
            else:
                mtp_hot += 1
                add("ASYNC-008", p, i, symbol=sym,
                    boundary="mtp_adapter_draft_step_host_sync",
                    evidence_lines=[i])
    inventory["mtp_adapter_host_sync_hot"] = mtp_hot
    inventory["mtp_adapter_host_sync_teardown"] = mtp_teardown

    # ---- ASYNC-004: host probs predictor -----------------------------------
    # predictor_bridge.{cpp,hpp} only define/declare the API; the audit target
    # is the per-layer hot-path call in qwen4_moe.cpp and the TopK wiring.
    PREDICTOR_API_FILES = {"predictor_bridge.cpp", "predictor_bridge.hpp"}
    for p in source_files:
        rel = relpath(repo, p)
        if p.name in WRAPPER_FILES or p.name in PREDICTOR_API_FILES:
            continue
        raw = p.read_text(errors="replace")
        lines = raw.splitlines()
        clean_lines = strip_comments(raw).splitlines()
        for i, cl in enumerate(clean_lines, start=1):
            if SUBMIT_PROBS_RE.search(cl):
                add("ASYNC-004", p, i, symbol="PredictorBridge::submitHostProbs",
                    boundary="predictor_probs_d2h")
            if TOPK_RE.search(cl) and "make_unique" in cl:
                add("ASYNC-004", p, i, symbol="TopKArgmaxPredictor",
                    boundary="predictor_fake_topk")

    # ---- ASYNC-005: per-layer cache->poll in MoE planning -----------------
    moe = scan_root / "qwen4_moe.cpp"
    if moe.exists():
        raw = moe.read_text(errors="replace")
        clean_lines = strip_comments(raw).splitlines()
        for i, cl in enumerate(clean_lines, start=1):
            if CACHE_POLL_RE.search(cl):
                add("ASYNC-005", moe, i, symbol="ExpertCache::poll(layer)",
                    boundary="per_layer_cache_poll")

    # ---- ASYNC-006: direct runtime sync APIs ------------------------------
    for p in source_files:
        if p.name in WRAPPER_FILES:
            continue
        raw = p.read_text(errors="replace")
        clean_lines = strip_comments(raw).splitlines()
        for i, cl in enumerate(clean_lines, start=1):
            if DIRECT_SYNC_RE.search(cl):
                add("ASYNC-006", p, i, boundary="direct_runtime_sync")

    # ---- summary -----------------------------------------------------------
    active = [f for f in findings if not f["allowlisted"]]
    counts = {"P0": 0, "P1": 0, "P2": 0}
    active_counts = {"P0": 0, "P1": 0, "P2": 0}
    for f in findings:
        counts[f["severity"]] += 1
        if not f["allowlisted"]:
            active_counts[f["severity"]] += 1
    if active_counts["P0"]:
        verdict = "BLOCKED"
    elif active_counts["P1"] or active_counts["P2"]:
        verdict = "INVENTORY"
    else:
        verdict = "CLEAN"

    head = None
    dirty = None
    untracked_count = None
    try:
        head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or None
        # dirty = tracked-file modifications only; untracked build artifacts
        # (build logs, __pycache__) are reported separately so they do not
        # masquerade as source-tree dirtiness.
        dirty = bool(subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=10).stdout.strip())
        untracked_count = len([
            ln for ln in subprocess.run(
                ["git", "-C", str(repo), "ls-files", "--others", "--exclude-standard"],
                capture_output=True, text=True, timeout=10).stdout.splitlines() if ln.strip()])
    except (OSError, subprocess.SubprocessError):
        pass

    return {
        "schema": SCHEMA,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).astimezone().isoformat(),
        "repo": str(repo),
        "git_head": head,
        "git_dirty": dirty,
        "untracked_count": untracked_count,
        "verdict": verdict,
        "summary": {"total": len(findings), "active": len(active),
                    "by_severity": counts, "active_by_severity": active_counts},
        "inventory": inventory,
        "findings": findings,
        "allowlist": allowlist,
    }


def render_md(report):
    lines = ["# Stage-3 真异步阻塞点静态检查（check_async_blocking.py）", ""]
    lines.append(f"- 仓库: `{report['repo']}`")
    if report.get("git_head"):
        lines.append(f"- HEAD: `{report['git_head']}`（dirty={report.get('git_dirty')}）")
    s = report["summary"]
    lines.append(f"- 总体结论: **{report['verdict']}** "
                 f"（active {s['active']}/{s['total']}；"
                 f"P0 {s['active_by_severity']['P0']}/{s['by_severity']['P0']}，"
                 f"P1 {s['active_by_severity']['P1']}/{s['by_severity']['P1']}，"
                 f"P2 {s['active_by_severity']['P2']}/{s['by_severity']['P2']}）")
    inv = report.get("inventory", {})
    if inv.get("layer_sync_callsites"):
        lines.append(f"- 逐层同步调用点清单: {inv['layer_sync_callsites']} "
                     f"（{json.dumps(inv.get('by_file', {}), ensure_ascii=False)}）")
    lines.append("")
    lines.append("| 规则 | 级别 | 位置 | 符号/边界 | 状态 |")
    lines.append("|---|---|---|---|---|")
    for f in report["findings"]:
        loc = f"{f['file']}:{f['line']}"
        if f.get("end_line") and f["end_line"] != f["line"]:
            loc += f"-{f['end_line']}"
        status = "ALLOWLISTED" if f["allowlisted"] else "ACTIVE"
        sym = f"{f.get('symbol','')} / {f.get('boundary','')}".strip(" /")
        lines.append(f"| {f['id']} | {f['severity']} | `{loc}` | "
                     f"{sym} | {status} |")
    lines.append("")
    for f in report["findings"]:
        if f["allowlisted"]:
            continue
        lines.append(f"## {f['id']} {f['severity']} `{f['file']}:{f['line']}` — {f['title']}")
        lines.append("")
        lines.append("```cpp")
        lines.append(f["snippet"])
        lines.append("```")
        if f.get("evidence_lines") and len(f["evidence_lines"]) > 1:
            lines.append(f"证据行: {f['file']}:{','.join(map(str, f['evidence_lines']))}")
        lines.append("")
    if not report["findings"]:
        lines.append("未发现已知阻塞模式（CLEAN）。")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=".", help="candidate worktree root (default: cwd)")
    ap.add_argument("--allowlist", default=None)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--md-out", default=None)
    args = ap.parse_args(argv)

    repo = Path(args.repo).resolve()
    if not repo.is_dir():
        print(f"repo not found: {repo}", file=sys.stderr)
        return 2
    try:
        allowlist = load_allowlist(Path(args.allowlist) if args.allowlist else None)
    except (OSError, json.JSONDecodeError, ValueError) as e:
        print(f"bad allowlist: {e}", file=sys.stderr)
        return 2

    report = scan_repo(repo, allowlist)
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.json_out:
        Path(args.json_out).write_text(payload + "\n")
    if args.md_out:
        Path(args.md_out).write_text(render_md(report))
    if not args.json_out and not args.md_out:
        print(payload)
    else:
        print(f"[{report['verdict']}] active={report['summary']['active']} "
              f"P0={report['summary']['active_by_severity']['P0']} "
              f"P1={report['summary']['active_by_severity']['P1']} "
              f"P2={report['summary']['active_by_severity']['P2']}")
        if args.json_out:
            print(f"json: {args.json_out}")
        if args.md_out:
            print(f"md:   {args.md_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
