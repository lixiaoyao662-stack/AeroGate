import os, csv, json
import numpy as np
from test_dual_alert_head import (
    u_y_list, u_gq_list, u_sq_list, u_files, extract_events
)

OUT = "outputs_paper_final/stage1_revision"
os.makedirs(OUT, exist_ok=True)

def clipped_ema_baseline(x, beta=0.05, delta=2.0):
    mu_prev = np.zeros(len(x), dtype=np.float64)
    mu = 0.0
    for t in range(len(x)):
        mu_prev[t] = mu
        j = float(x[t]) - mu
        mu = mu + beta * min(j, delta)
    return mu_prev

def build_8factor_scores(gq_list, sq_list, beta=0.05, delta=2.0):
    specs = [
        ("A1", 0.7, 0.3, "shared", "mean"),
        ("A2", 0.7, 0.3, "indep",  "mean"),
        ("A3", 0.5, 0.5, "shared", "mean"),
        ("A4", 0.5, 0.5, "indep",  "mean"),
        ("A5", 0.7, 0.3, "shared", "max"),
        ("A6", 0.7, 0.3, "indep",  "max"),
        ("A7", 0.5, 0.5, "shared", "max"),
        ("A8", 0.5, 0.5, "indep",  "max"),
    ]
    out = {s[0]: [] for s in specs}
    for gq, sq in zip(gq_list, sq_list):
        G = gq.astype(np.float64)
        S = sq.astype(np.float64)
        J_G = G - clipped_ema_baseline(G, beta, delta)
        J_S = S - clipped_ema_baseline(S, beta, delta)
        mu_73 = clipped_ema_baseline(0.7 * G + 0.3 * S, beta, delta)
        mu_55 = clipped_ema_baseline(0.5 * G + 0.5 * S, beta, delta)
        for name, a, b, bm, am in specs:
            if bm == "shared":
                mu_U = mu_73 if abs(a - 0.7) < 1e-6 else mu_55
                RG, RS = G - mu_U, S - mu_U
            else:
                RG, RS = J_G, J_S
            sc = (a * RG + b * RS) if am == "mean" else (np.maximum(a * RG, b * RS) / max(a, b))
            out[name].append(sc.astype(np.float32))
    return out

def strict_thr_arr(norm_s, B):
    n_norm = len(norm_s)
    max_fa = int(np.floor(B * n_norm / 1000.0))
    s_sorted = np.sort(norm_s)[::-1]
    thr = float(s_sorted[max_fa]) if max_fa < n_norm else float(s_sorted[-1]) - 1e-6
    while np.sum(norm_s > thr) > max_fa:
        thr = float(np.nextafter(np.float32(thr), np.float32(np.inf)))
    return thr

def eval_events_with_vid_thrs(ss_list, vid_thr, u_events):
    """Returns per-event arrays of shape [N_ev]: det, nt, r1, r5, delay_s (nan if missed)."""
    N = len(u_events)
    det = np.zeros(N, dtype=np.int32)
    nt  = np.zeros(N, dtype=np.int32)
    r1  = np.zeros(N, dtype=np.int32)
    r5  = np.zeros(N, dtype=np.int32)
    dly = np.full(N, np.nan, dtype=np.float64)
    for ei, (vi, st_f, ed_f, is_f0) in enumerate(u_events):
        al = (ss_list[vi] > vid_thr[vi])
        prev_al = np.concatenate([[False], al[:-1]])
        if np.any((al & (~prev_al))[st_f:ed_f+1]):
            nt[ei] = 1
        hits = np.where(al[st_f:ed_f+1])[0]
        if len(hits) > 0:
            det[ei] = 1
            d_sec = int(hits[0]) / 6.0
            dly[ei] = d_sec
            if d_sec <= 1.0 + 1e-9: r1[ei] = 1
            if d_sec <= 5.0 + 1e-9: r5[ei] = 1
    return dict(det=det, nt=nt, r1=r1, r5=r5, dly=dly)

def paired_latency_stats(res_a, res_b, mask=None):
    """Compares B vs A (diff = delay_B - delay_A; negative means B is earlier)."""
    both = (res_a["det"] == 1) & (res_b["det"] == 1)
    if mask is not None:
        both = both & mask
    da = res_a["dly"][both]
    db = res_b["dly"][both]
    diff = db - da
    n = int(len(diff))
    if n == 0:
        return dict(n_joint=0, b_earlier=0, tied=0, b_later=0, med_diff_s=None, mean_diff_s=None)
    return dict(
        n_joint=n,
        b_earlier=int(np.sum(diff < -1e-9)),
        tied=int(np.sum(np.abs(diff) <= 1e-9)),
        b_later=int(np.sum(diff > 1e-9)),
        med_diff_s=float(np.median(diff)),
        mean_diff_s=float(np.mean(diff)),
    )

def video_bootstrap_ci(vid_num_mat, vid_den_vec, n_boot=20000, seed=2026):
    """
    vid_num_mat: [n_vids] float array of per-video numerator differences (e.g., det_B - det_A)
    vid_den_vec: [n_vids] float array of per-video event counts
    Returns (point_pp, ci_lo_pp, ci_hi_pp).
    """
    n_vids = len(vid_den_vec)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_vids, size=(n_boot, n_vids))
    num_b = vid_num_mat[idx].sum(axis=1)
    den_b = np.maximum(1.0, vid_den_vec[idx].sum(axis=1))
    vals = 100.0 * num_b / den_b
    pt = 100.0 * float(vid_num_mat.sum()) / max(1.0, float(vid_den_vec.sum()))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return pt, float(lo), float(hi)

n_vids = len(u_y_list)
u_events = [(vi, st_f, ed_f, st_f == 0) for vi, yv in enumerate(u_y_list) for st_f, ed_f in extract_events(yv)]
ev_vi  = np.array([e[0] for e in u_events], dtype=np.int32)
ev_mid = np.array([not e[3] for e in u_events], dtype=bool)
vid_den_all = np.bincount(ev_vi, minlength=n_vids).astype(np.float64)
vid_den_mid = np.bincount(ev_vi[ev_mid], minlength=n_vids).astype(np.float64)

def ev_to_vid(arr, mid_only=False):
    if mid_only:
        return np.bincount(ev_vi[ev_mid], weights=arr[ev_mid], minlength=n_vids).astype(np.float64)
    return np.bincount(ev_vi, weights=arr, minlength=n_vids).astype(np.float64)

heads = build_8factor_scores(u_gq_list, u_sq_list)
summary = {}

# =====================================================================
# 1. UIT 5-FOLD CROSS-VIDEO CALIBRATION: PAIRED LATENCY + 20,000x BOOTSTRAP
# =====================================================================
rng_split = np.random.default_rng(2026)
perm = rng_split.permutation(n_vids)
folds = np.array_split(perm, 5)

print("================ [1] UIT 5-FOLD CROSS-VIDEO CALIBRATION: A8 vs A1 ================")
summary["uit_5fold_A8_vs_A1"] = {}
for B in (5.0, 10.0, 20.0):
    res_B = {}
    for m in ("A1", "A4", "A7", "A8"):
        vid_thr = np.zeros(n_vids, dtype=np.float64)
        for test_idx in folds:
            tset = set(int(i) for i in test_idx)
            cal_norm = np.concatenate([heads[m][i][u_y_list[i] == 0] for i in range(n_vids) if i not in tset])
            thr = strict_thr_arr(cal_norm, B)
            for i in test_idx:
                vid_thr[i] = thr
        res_B[m] = eval_events_with_vid_thrs(heads[m], vid_thr, u_events)

    lat_all = paired_latency_stats(res_B["A1"], res_B["A8"])
    lat_mid = paired_latency_stats(res_B["A1"], res_B["A8"], mask=ev_mid)

    ci_det  = video_bootstrap_ci(ev_to_vid(res_B["A8"]["det"] - res_B["A1"]["det"]), vid_den_all)
    ci_nt   = video_bootstrap_ci(ev_to_vid(res_B["A8"]["nt"]  - res_B["A1"]["nt"]),  vid_den_all)
    ci_r1   = video_bootstrap_ci(ev_to_vid(res_B["A8"]["r1"]  - res_B["A1"]["r1"]),  vid_den_all)
    ci_mdet = video_bootstrap_ci(ev_to_vid(res_B["A8"]["det"] - res_B["A1"]["det"], True), vid_den_mid)
    ci_mr1  = video_bootstrap_ci(ev_to_vid(res_B["A8"]["r1"]  - res_B["A1"]["r1"],  True), vid_den_mid)
    ci_mr5  = video_bootstrap_ci(ev_to_vid(res_B["A8"]["r5"]  - res_B["A1"]["r5"],  True), vid_den_mid)

    print(f"\n--- Target {B:.0f} FA/1k (5-Fold Held-Out Video Calibration) ---")
    print(f"  Paired Latency (ALL 629): joint={lat_all['n_joint']} | A8 earlier={lat_all['b_earlier']} | tied={lat_all['tied']} | A8 later={lat_all['b_later']} | med_diff={lat_all['med_diff_s']:.3f}s | mean_diff={lat_all['mean_diff_s']:.3f}s")
    print(f"  Paired Latency (MID 612): joint={lat_mid['n_joint']} | A8 earlier={lat_mid['b_earlier']} | tied={lat_mid['tied']} | A8 later={lat_mid['b_later']} | med_diff={lat_mid['med_diff_s']:.3f}s | mean_diff={lat_mid['mean_diff_s']:.3f}s")
    print(f"  Bootstrap 95% CI (A8 - A1, 20k videos):")
    print(f"    Det (all):  {ci_det[0]:+6.2f} pp [{ci_det[1]:+6.2f}, {ci_det[2]:+6.2f}]  (dN={int(res_B['A8']['det'].sum()-res_B['A1']['det'].sum()):+d})")
    print(f"    NT  (all):  {ci_nt[0]:+6.2f} pp [{ci_nt[1]:+6.2f}, {ci_nt[2]:+6.2f}]  (dN={int(res_B['A8']['nt'].sum()-res_B['A1']['nt'].sum()):+d})")
    print(f"    R@1s(all):  {ci_r1[0]:+6.2f} pp [{ci_r1[1]:+6.2f}, {ci_r1[2]:+6.2f}]  (dN={int(res_B['A8']['r1'].sum()-res_B['A1']['r1'].sum()):+d})")
    print(f"    mDet(mid):  {ci_mdet[0]:+6.2f} pp [{ci_mdet[1]:+6.2f}, {ci_mdet[2]:+6.2f}]  (dN={int(res_B['A8']['det'][ev_mid].sum()-res_B['A1']['det'][ev_mid].sum()):+d})")
    print(f"    mR1 (mid):  {ci_mr1[0]:+6.2f} pp [{ci_mr1[1]:+6.2f}, {ci_mr1[2]:+6.2f}]  (dN={int(res_B['A8']['r1'][ev_mid].sum()-res_B['A1']['r1'][ev_mid].sum()):+d})")
    print(f"    mR5 (mid):  {ci_mr5[0]:+6.2f} pp [{ci_mr5[1]:+6.2f}, {ci_mr5[2]:+6.2f}]  (dN={int(res_B['A8']['r5'][ev_mid].sum()-res_B['A1']['r5'][ev_mid].sum()):+d})")

    summary["uit_5fold_A8_vs_A1"][f"{int(B)}"] = dict(
        lat_all=lat_all, lat_mid=lat_mid,
        ci_det=ci_det, ci_nt=ci_nt, ci_r1=ci_r1,
        ci_mdet=ci_mdet, ci_mr1=ci_mr1, ci_mr5=ci_mr5
    )

# =====================================================================
# 2. DUAL-MAX 3-FACTOR MEAN MAIN EFFECTS: 20,000x VIDEO BOOTSTRAP CIs
# =====================================================================
print("\n================ [2] DUAL-MAX 3-FACTOR MEAN MAIN EFFECTS (PROTOCOL B, 20k BOOTSTRAP) ================")
summary["uit_protB_main_effects"] = {}
for B in (5.0, 10.0, 20.0):
    res_P = {}
    for m in ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"):
        all_norm = np.concatenate([heads[m][i][u_y_list[i] == 0] for i in range(n_vids)])
        thr = strict_thr_arr(all_norm, B)
        res_P[m] = eval_events_with_vid_thrs(heads[m], np.full(n_vids, thr), u_events)

    vdet = {m: ev_to_vid(res_P[m]["det"]) for m in res_P}
    vnt  = {m: ev_to_vid(res_P[m]["nt"])  for m in res_P}

    contrasts = {
        "Main_EqualScale": 0.25 * ((vdet["A3"]-vdet["A1"]) + (vdet["A4"]-vdet["A2"]) + (vdet["A7"]-vdet["A5"]) + (vdet["A8"]-vdet["A6"])),
        "Main_MaxVsMean":  0.25 * ((vdet["A5"]-vdet["A1"]) + (vdet["A6"]-vdet["A2"]) + (vdet["A7"]-vdet["A3"]) + (vdet["A8"]-vdet["A4"])),
        "Main_IndepBase":  0.25 * ((vdet["A2"]-vdet["A1"]) + (vdet["A4"]-vdet["A3"]) + (vdet["A6"]-vdet["A5"]) + (vdet["A8"]-vdet["A7"])),
        "A8_minus_A1":     vdet["A8"] - vdet["A1"],
        "A8_minus_A4":     vdet["A8"] - vdet["A4"],
        "A8_minus_A7":     vdet["A8"] - vdet["A7"],
        "A7_minus_A3":     vdet["A7"] - vdet["A3"],
        "A4_minus_A1":     vdet["A4"] - vdet["A1"],
    }
    print(f"\n--- Protocol B | Budget <= {B:.0f} FA/1k (Det coverage, 629 events) ---")
    b_dict = {}
    for cname, vdiff in contrasts.items():
        pt, lo, hi = video_bootstrap_ci(vdiff, vid_den_all)
        dn = float(vdiff.sum())
        print(f"  {cname:16s}: {dn:+7.2f} ev | {pt:+6.2f} pp  95% CI [{lo:+6.2f}, {hi:+6.2f}]")
        b_dict[cname] = dict(delta_events=dn, point_pp=pt, ci_lo_pp=lo, ci_hi_pp=hi)
    summary["uit_protB_main_effects"][f"{int(B)}"] = b_dict

# =====================================================================
# 3. EXACT UNROUNDED 7-SCENE MEANS FOR DINOv2-B/14 (VERIFY Unrest 224)
# =====================================================================
vitb_csv = "outputs_paper_final/stage2_3_drone_gpu/scenes_dinov2_vitb14_full.csv"
if os.path.exists(vitb_csv):
    print("\n================ [3] EXACT UNROUNDED 7-SCENE MEANS (DINOv2-B/14) ================")
    with open(vitb_csv) as f:
        rows = list(csv.DictReader(f))
    cols = [k for k in rows[0].keys() if k != "scene"]
    vitb_means = {}
    for c in cols:
        vals = [float(r[c]) for r in rows]
        m = float(np.mean(vals))
        vitb_means[c] = m
        print(f"  {c:18s}: {m:.4f}")
    summary["vitb14_drone_exact_means"] = vitb_means
else:
    print(f"\n[WARN] {vitb_csv} not found.")

out_json = os.path.join(OUT, "optionB_cpu_stats.json")
with open(out_json, "w") as f:
    json.dump(summary, f, indent=2)
print("\nSAVED:", out_json)
