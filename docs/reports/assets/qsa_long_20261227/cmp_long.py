#!/usr/bin/env python3
"""Cross-check engine QSA dumps vs read-only llama.cpp oracle dumps (long ctx).

Compares, per dumped position and QSA layer:
  indexer query vectors, cached pooled keys, raw pool scores, top-k pool sets,
  final selected cell sets, and final logits.
All paths are /tmp evidence only; nothing here is committed.
"""
import os, re, sys, json, glob
import numpy as np

REF = "/tmp/qsa_cross/ref_long"
ENG = "/tmp/qsa_cross/eng_long"
POS = [2047, 2051, 2052, 2055, 2100, 2200]
IDIM, INH, KP = 128, 4, 4
TOPK_CELLS = 2048
TOP_POOLS = TOPK_CELLS // KP

def load_meta():
    meta = {}
    with open(os.path.join(REF, "meta.txt")) as f:
        for line in f:
            m = re.match(r"p=(\d+) name=(\S+) type=(\S+) n=(\d+) ne=\[([^\]]*)\]", line.strip())
            if not m:
                continue
            p, name, typ, n, nes = m.groups()
            ne = [int(x) for x in nes.split(",")]
            meta[(int(p), name)] = (typ, int(n), ne)
    return meta

def rd(path, dtype):
    return np.fromfile(path, dtype=dtype)

def cos(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    da = np.linalg.norm(a); db = np.linalg.norm(b)
    if da == 0 or db == 0:
        return float("nan")
    return float(np.dot(a, b) / (da * db))

def jaccard(a, b):
    a = set(int(x) for x in a); b = set(int(x) for x in b)
    if not a and not b:
        return 1.0, 0, 0, 0
    inter = len(a & b); union = len(a | b)
    return inter / union if union else 1.0, inter, len(a), len(b)

def oracle_sel_cells(p, il, meta):
    key = (p, f"indexer_sel-{il}")
    typ, nmeta, ne = meta[key]
    raw = rd(os.path.join(REF, f"p{p}_indexer_sel-{il}.bin"), np.float32)
    # Buffer is capacity-sized (e.g. 576*4); only the first P+1 rows are real
    # mask entries. Padding beyond n_kv must NOT be interpreted as selected.
    n = p + 1
    x = raw[:n]
    uniq = np.unique(x[np.isfinite(x)])
    # detect keep encoding: zeros = selected (mask path), or ones = selected
    if np.any(x == 0.0):
        cells = np.where(x == 0.0)[0]
    elif np.any(x == 1.0):
        cells = np.where(x == 1.0)[0]
    else:
        cells = np.array([], dtype=np.int64)
    return cells.astype(np.int64), x, uniq

def main():
    meta = load_meta()
    result = {"positions": {}}
    overall_cell_j = []
    overall_score_cos = []
    overall_q_cos = []
    overall_pool_cos = []
    overall_logits = []

    for P in POS:
        n = P + 1
        n_pool = n // KP
        n_pool_ceil = (n + KP - 1) // KP
        layers = sorted(int(m.group(1)) for f in glob.glob(os.path.join(REF, f"p{P}_indexer_q-*.bin"))
                        for m in [re.search(r"indexer_q-(\d+)\.bin", f)])
        pres = {"n": n, "n_pool_full": n_pool, "n_pool_ceil": n_pool_ceil,
                "layers": {}, "logits": {}}
        cell_j = []; sc_cos = []; q_cos = []; pool_cos = []; topk_j = []
        for il in layers:
            er = f"{ENG}/qsa_p{P}_L{il}_"
            # query
            eq = rd(er + "q.f32", np.float32)
            oq = rd(f"{REF}/p{P}_indexer_q-{il}.bin", np.float32)
            qc = cos(eq, oq); q_cos.append(qc)
            # pooled keys: row counts are file-size driven (tail pool may be
            # partial). Compare the common prefix of valid pools.
            ep_raw = rd(er + "pools_all.f32", np.float32)
            ep_rows = ep_raw.size // IDIM
            ep = ep_raw.reshape(ep_rows, IDIM)
            ok = rd(f"{REF}/p{P}_indexer_k-{il}.bin", np.float32)
            cap = ok.size // IDIM
            okr_all = ok.reshape(cap, IDIM)
            R = int(min(ep_rows, cap, n_pool_ceil))
            epc, okc = ep[:R], okr_all[:R]
            pc = cos(epc.reshape(-1), okc.reshape(-1))
            # per-row cosine median (alignment sanity)
            rowcos = [cos(epc[r], okc[r]) for r in range(R)]
            pool_cos.append(pc)
            # scores (same common prefix)
            es_all = rd(er + "scores.f32", np.float32)
            osc_all = rd(f"{REF}/p{P}_indexer_score-{il}.bin", np.float32)
            Rs = int(min(es_all.size, osc_all.size, R))
            es, osc = es_all[:Rs], osc_all[:Rs]
            scc = cos(es, osc); sc_cos.append(scc)
            pear = float(np.corrcoef(es, osc)[0, 1]) if es.std() > 0 and osc.std() > 0 else float("nan")
            # top-k pool sets
            etp = rd(er + "pools_sel.i32", np.int32)
            otp = rd(f"{REF}/p{P}_indexer_top_k-{il}.bin", np.int32)
            # oracle indices are into gathered score axis (cap); restrict to valid pools
            otp_valid = otp[(otp >= 0) & (otp < n_pool_ceil)]
            tj, ti, ea, ob = jaccard(etp, otp_valid)
            topk_j.append(tj)
            # cells
            ec = rd(er + "cells.i32", np.int32)
            oc, selraw, uniq = oracle_sel_cells(P, il, meta)
            cj, ci, ec_n, oc_n = jaccard(ec, oc)
            cell_j.append(cj)
            overall_cell_j.append(cj)
            # symmetric difference sample
            es_set = set(int(x) for x in ec); os_set = set(int(x) for x in oc)
            only_eng = sorted(es_set - os_set)[:8]
            only_ora = sorted(os_set - es_set)[:8]
            pres["layers"][il] = {
                "q_cos": qc, "pool_flat_cos": pc,
                "pool_rows_eng": int(ep_rows), "pool_rows_ora_cap": int(cap),
                "pool_rows_compared": int(R), "score_rows_compared": int(Rs),
                "pool_row_cos_min": float(np.min(rowcos)), "pool_row_cos_med": float(np.median(rowcos)),
                "score_cos": scc, "score_pearson": pear,
                "eng_score_top": sorted([(round(float(v),3), i) for i, v in enumerate(es)], reverse=True)[:3],
                "ora_score_top": sorted([(round(float(v),3), i) for i, v in enumerate(osc)], reverse=True)[:3],
                "topk_jaccard": tj, "topk_inter": ti, "eng_topk_n": ea, "ora_topk_n": ob,
                "cell_jaccard": cj, "cell_inter": ci, "eng_cells_n": ec_n, "ora_cells_n": oc_n,
                "sel_uniq_finite": [float(x) for x in uniq[:6]],
                "only_eng": only_eng, "only_ora": only_ora,
                "eng_cells_head": [int(x) for x in ec[:6]],
                "ora_cells_head": [int(x) for x in oc[:6]],
            }
        # logits
        elg = rd(f"{ENG}/logits_p{P}.f32", np.float32)
        olg = rd(f"{REF}/logits_p{P}.f32", np.float32)
        assert elg.size == olg.size, (elg.size, olg.size)
        lc = cos(elg, olg)
        li = int(np.argmax(elg)); oi = int(np.argmax(olg))
        def top10(x): return set(np.argsort(x)[-10:][::-1].tolist())
        et10, ot10 = top10(elg), top10(olg)
        def margin(x, idx):
            s = np.sort(x)[::-1]; return float(s[0] - s[1])
        pres["logits"] = {
            "n": int(elg.size), "cos": lc,
            "maxabs": float(np.max(np.abs(elg - olg))),
            "meanabs": float(np.mean(np.abs(elg - olg))),
            "eng_argmax": li, "ora_argmax": oi, "argmax_match": li == oi,
            "top10_overlap": len(et10 & ot10),
            "eng_margin": margin(elg, li), "ora_margin": margin(olg, oi),
            "eng_top5": [(int(i), round(float(elg[i]), 3)) for i in np.argsort(elg)[-5:][::-1]],
            "ora_top5": [(int(i), round(float(olg[i]), 3)) for i in np.argsort(olg)[-5:][::-1]],
        }
        overall_logits.append(lc)
        overall_q_cos += q_cos; overall_pool_cos += pool_cos; overall_score_cos += sc_cos
        result["positions"][str(P)] = pres

    def summ(xs):
        xs = np.array(xs, dtype=np.float64)
        return {"min": float(np.min(xs)), "median": float(np.median(xs)),
                "mean": float(np.mean(xs)), "max": float(np.max(xs))}
    result["aggregate"] = {
        "q_cos": summ(overall_q_cos),
        "pool_flat_cos": summ(overall_pool_cos),
        "score_cos": summ(overall_score_cos),
        "cell_jaccard": summ(overall_cell_j),
        "logits_cos": summ(overall_logits),
        "cell_j_lt_0p999": int(sum(1 for x in overall_cell_j if x < 0.999)),
        "cell_j_lt_0p99": int(sum(1 for x in overall_cell_j if x < 0.99)),
        "n_layer_pos_pairs": len(overall_cell_j),
    }
    with open("/tmp/qsa_cross/cmp_long_result.json", "w") as f:
        json.dump(result, f, indent=2)

    # human report
    print("=" * 78)
    print("AGGREGATE over %d (pos x QSA-layer) pairs" % len(overall_cell_j))
    for k in ["q_cos", "pool_flat_cos", "score_cos", "cell_jaccard", "logits_cos"]:
        s = result["aggregate"][k]
        print(f"  {k:14s} min={s['min']:.6f} med={s['median']:.6f} mean={s['mean']:.6f}")
    print("  cell_j<0.999:", result["aggregate"]["cell_j_lt_0p999"],
          " cell_j<0.99:", result["aggregate"]["cell_j_lt_0p99"])
    for P in POS:
        pres = result["positions"][str(P)]
        lg = pres["logits"]
        cjs = [v["cell_jaccard"] for v in pres["layers"].values()]
        scs = [v["score_cos"] for v in pres["layers"].values()]
        print("-" * 78)
        print(f"P={P} n={pres['n']} n_pool_ceil={pres['n_pool_ceil']} layers={len(pres['layers'])}")
        print(f"  logits cos={lg['cos']:.6f} maxabs={lg['maxabs']:.3f} meanabs={lg['meanabs']:.4f} "
              f"argmax eng={lg['eng_argmax']} ora={lg['ora_argmax']} match={lg['argmax_match']} "
              f"top10ov={lg['top10_overlap']}/10 margins {lg['eng_margin']:.3f}/{lg['ora_margin']:.3f}")
        print(f"  score_cos min={min(scs):.6f} med={np.median(scs):.6f} | "
              f"cell_j min={min(cjs):.6f} med={np.median(cjs):.6f}")
        # show worst layer detail
        worst = min(pres["layers"].items(), key=lambda kv: kv[1]["cell_jaccard"])
        il, d = worst
        print(f"  worst-cell layer L{il}: cell_j={d['cell_jaccard']:.6f} "
              f"eng_n={d['eng_cells_n']} ora_n={d['ora_cells_n']} inter={d['cell_inter']} "
              f"topk_j={d['topk_jaccard']:.4f} score_cos={d['score_cos']:.6f} "
              f"pool_row_min={d['pool_row_cos_min']:.5f}")
        if d["only_eng"] or d["only_ora"]:
            print(f"      only_eng={d['only_eng']} only_ora={d['only_ora']}")
    print("=" * 78)
    print("wrote /tmp/qsa_cross/cmp_long_result.json")

if __name__ == "__main__":
    main()
