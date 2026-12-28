import os, csv
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from test_dual_alert_head import (
    d_all, r_onl_d, scenes, videos, y_d, M_d, zvl, zs, gate_d, s30_d,
    d_y_list, d_gq_list, d_sq_list, d_s30q_list, vid_keys_d,
    u_y_list, u_gq_list, u_sq_list, u_s30q_list, u_files,
    y_u, M_u, vl_u, stu_m_u, r_onl_u, lens_u, sigmoid, extract_events
)

OUT = "outputs_paper_final/stage1_revision"
os.makedirs(OUT, exist_ok=True)

u_sc = sorted(np.unique(scenes))

# =====================================================================
# HELPERS
# =====================================================================
def drone_metrics(score):
    sc_auc, sc_ap = {}, {}
    for sc in u_sc:
        m = (scenes == sc)
        sc_auc[sc] = 100.0 * roc_auc_score(y_d[m], score[m])
        sc_ap[sc]  = 100.0 * average_precision_score(y_d[m], score[m])
    return float(np.mean(list(sc_auc.values()))), float(np.mean(list(sc_ap.values()))), sc_auc, sc_ap

def uit_metrics(score):
    pool_auc = 100.0 * roc_auc_score(y_u, score)
    pool_ap  = 100.0 * average_precision_score(y_u, score)
    aucs = []
    pos = 0
    for L in lens_u:
        yv = y_u[pos:pos+L]
        sv = score[pos:pos+L]
        pos += L
        if yv.min() < yv.max():
            aucs.append(100.0 * roc_auc_score(yv, sv))
    return pool_auc, pool_ap, float(np.mean(aucs))

def clipped_ema_baseline(x, beta=0.05, delta=2.0):
    """Returns pre-update baseline mu_{t-1} for each t, with mu_0 = 0."""
    mu_prev = np.zeros(len(x), dtype=np.float64)
    mu = 0.0
    for t in range(len(x)):
        mu_prev[t] = mu
        j = float(x[t]) - mu
        mu = mu + beta * min(j, delta)
    return mu_prev

def build_8factor_scores(gq_list, sq_list, stride, beta=0.05, delta=2.0):
    """Exact A1-A8 definitions from AeroGate_Revision_Plan.md Section 4.2."""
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
        G = gq[::stride].astype(np.float64)
        S = sq[::stride].astype(np.float64)
        mu_G = clipped_ema_baseline(G, beta, delta)
        mu_S = clipped_ema_baseline(S, beta, delta)
        J_G = G - mu_G
        J_S = S - mu_S
        mu_U_73 = clipped_ema_baseline(0.7 * G + 0.3 * S, beta, delta)
        mu_U_55 = clipped_ema_baseline(0.5 * G + 0.5 * S, beta, delta)
        for name, a, b, base_mode, agg_mode in specs:
            if base_mode == "shared":
                mu_U = mu_U_73 if abs(a - 0.7) < 1e-6 else mu_U_55
                RG = G - mu_U
                RS = S - mu_U
            else:
                RG = J_G
                RS = J_S
            if agg_mode == "mean":
                sc = a * RG + b * RS
            else:
                sc = np.maximum(a * RG, b * RS) / max(a, b)
            out[name].append(sc.astype(np.float32))
    return out

def strict_thr(ys_list, ss_list, B):
    norm_s = np.concatenate([s[y == 0] for y, s in zip(ys_list, ss_list)])
    n_norm = len(norm_s)
    max_fa = int(np.floor(B * n_norm / 1000.0))
    s_sorted = np.sort(norm_s)[::-1]
    thr = float(s_sorted[max_fa]) if max_fa < n_norm else float(s_sorted[-1]) - 1e-6
    while np.sum(norm_s > thr) > max_fa:
        thr = float(np.nextafter(np.float32(thr), np.float32(np.inf)))
    return thr, int(np.sum(norm_s > thr)), n_norm

def count_fp_onsets(y_bin, alert_bin):
    fp = (y_bin == 0) & (alert_bin == 1)
    if len(fp) == 0:
        return 0
    return int(np.sum(fp[1:] & (~fp[:-1])) + (1 if fp[0] else 0))

def eval_drone_head(d_ys_list, d_raw_events, ss_list, B):
    thr, fa_cnt, n_norm = strict_thr(d_ys_list, ss_list, B)
    fp_ons = sum(count_fp_onsets(ys, (ss > thr).astype(int)) for ys, ss in zip(d_ys_list, ss_list))
    det = t05 = r1 = r5 = new_trig = 0
    delays = []
    ev_det = []
    for vi, st_f, ed_f in d_raw_events:
        first_step = int(np.ceil(st_f / 16.0))
        last_step  = int(np.floor(ed_f / 16.0))
        if first_step > last_step:
            ev_det.append((vi, 0, 0))
            continue
        al = (ss_list[vi] > thr)
        seg = al[first_step:last_step+1]
        hits = np.where(seg)[0]
        # Rising-edge new trigger inside [first_step, last_step]:
        # a step k in [first_step, last_step] with al[k]==1 and (k==0 or al[k-1]==0)
        prev_al = np.concatenate([[False], al[:-1]])
        rise_seg = (al & (~prev_al))[first_step:last_step+1]
        if np.any(rise_seg):
            new_trig += 1
        if len(hits) > 0:
            det += 1
            hit_frame = (first_step + int(hits[0])) * 16
            d_sec = max(0.0, (hit_frame - st_f) / 30.0)
            delays.append(d_sec)
            if int(hits[0]) <= 5: t05 += 1
            if d_sec <= 1.0 + 1e-9: r1 += 1
            if d_sec <= 5.0 + 1e-9: r5 += 1
            ev_det.append((vi, 1, int(d_sec <= 1.0 + 1e-9)))
        else:
            ev_det.append((vi, 0, 0))
    medd = float(np.median(delays)) if delays else float("nan")
    return dict(thr=thr, fa1k=fa_cnt*1000.0/n_norm, fp_dec=fa_cnt, fp_ons=fp_ons,
                det=det, new_trig=new_trig, t05=t05, r1=r1, r5=r5, medd=medd, ev_det=ev_det)

def eval_uit_head(u_y_list, u_events, ss_list, B):
    thr, fa_cnt, n_norm = strict_thr(u_y_list, ss_list, B)
    fp_ons = sum(count_fp_onsets(ys, (ss > thr).astype(int)) for ys, ss in zip(u_y_list, ss_list))
    det = mid_det = r1_all = r1_mid = r5_mid = new_trig = mid_new_trig = 0
    delays = []
    ev_flags = []  # (vi, is_f0, det, r1, r5, new_trig)
    for vi, st_f, ed_f, is_f0 in u_events:
        al = (ss_list[vi] > thr)
        seg = al[st_f:ed_f+1]
        hits = np.where(seg)[0]
        prev_al = np.concatenate([[False], al[:-1]])
        has_rise = int(np.any((al & (~prev_al))[st_f:ed_f+1]))
        new_trig += has_rise
        if not is_f0:
            mid_new_trig += has_rise
        if len(hits) > 0:
            det += 1
            if not is_f0: mid_det += 1
            d_sec = int(hits[0]) / 6.0
            delays.append(d_sec)
            is_r1 = int(d_sec <= 1.0 + 1e-9)
            is_r5 = int(d_sec <= 5.0 + 1e-9)
            r1_all += is_r1
            if not is_f0:
                r1_mid += is_r1
                r5_mid += is_r5
            ev_flags.append((vi, is_f0, 1, is_r1, is_r5, has_rise))
        else:
            ev_flags.append((vi, is_f0, 0, 0, 0, has_rise))
    medd = float(np.median(delays)) if delays else float("nan")
    return dict(thr=thr, fa1k=fa_cnt*1000.0/n_norm, fp_dec=fa_cnt, fp_ons=fp_ons,
                det=det, mid_det=mid_det, new_trig=new_trig, mid_new_trig=mid_new_trig,
                r1_all=r1_all, r1_mid=r1_mid, r5_mid=r5_mid, medd=medd, ev_flags=ev_flags)

# =====================================================================
# E2: STUDENT WEIGHT lambda_S 13-POINT SWEEP
# =====================================================================
wV_u_def = 0.45 * sigmoid((r_onl_u - 0.78) / 0.03)
gate_u_def = (1.0 - wV_u_def) * M_u + wV_u_def * vl_u

lambdas = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.70, 1.00]
print("\n================ E2: STUDENT WEIGHT lambda_S SWEEP (13 POINTS) ================")
print(f"{'lam_S':>5s} | {'D_Mac7':>7s} | {'D_AP':>6s} | {'D_CR':>6s} | {'D_Sol':>6s} | {'D_Veh':>6s} || {'U_Pool':>7s} | {'U_AP':>6s} | {'U_44v':>6s} | {'Mean2':>6s}")
e2_rows = []
for lam in lambdas:
    sd = (1.0 - lam) * gate_d + lam * zs
    su = (1.0 - lam) * gate_u_def + lam * stu_m_u
    d_auc, d_ap, d_sc, _ = drone_metrics(sd)
    u_auc, u_ap, u_44 = uit_metrics(su)
    mean2 = 0.5 * (d_auc + u_auc)
    print(f"{lam:5.2f} | {d_auc:7.2f} | {d_ap:6.2f} | {d_sc['Crossroads']:6.2f} | {d_sc['Solar Panel Inspection']:6.2f} | {d_sc['Vehicle Roundabout']:6.2f} || {u_auc:7.2f} | {u_ap:6.2f} | {u_44:6.2f} | {mean2:6.2f}")
    row = {"lambda_S": lam, "drone_macro7_auroc": d_auc, "drone_macro7_ap": d_ap,
           "uit_pooled_auroc": u_auc, "uit_pooled_ap": u_ap, "uit_44vid_auroc": u_44, "two_bench_mean": mean2}
    for sc in u_sc:
        row[f"drone_{sc}"] = d_sc[sc]
    e2_rows.append(row)

with open(os.path.join(OUT, "e2_lambda_s_sweep.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(e2_rows[0].keys()))
    w.writeheader(); w.writerows(e2_rows)

# =====================================================================
# E3: GATE HYPERPARAMETER SENSITIVITY (tau, T, w_max)
# =====================================================================
print("\n================ E3: GATE HYPERPARAMETER SENSITIVITY (tau, T, w_max) ================")
e3_rows = []
gate_sweeps = [
    ("tau",   [0.70, 0.74, 0.78, 0.82, 0.86]),
    ("T",     [0.01, 0.02, 0.03, 0.05, 0.10]),
    ("w_max", [0.25, 0.35, 0.45, 0.55, 0.65]),
]
print(f"{'Param':>6s} | {'Val':>5s} | {'GM_D7':>6s} | {'AG_D7':>6s} | {'AG_CR':>6s} | {'AG_Rwy':>6s} | {'AG_Veh':>6s} || {'AG_U_P':>6s} | {'AG_U44':>6s}")
for pname, vals in gate_sweeps:
    for val in vals:
        tau = val if pname == "tau" else 0.78
        T   = val if pname == "T" else 0.03
        wm  = val if pname == "w_max" else 0.45
        wVd = wm * sigmoid((r_onl_d - tau) / T)
        wVu = wm * sigmoid((r_onl_u - tau) / T)
        gmd = (1.0 - wVd) * M_d + wVd * zvl
        gmu = (1.0 - wVu) * M_u + wVu * vl_u
        agd = 0.70 * gmd + 0.30 * zs
        agu = 0.70 * gmu + 0.30 * stu_m_u
        gm_d7, _, _, _ = drone_metrics(gmd)
        ag_d7, ag_dap, ag_sc, _ = drone_metrics(agd)
        ag_up, ag_uap, ag_u44 = uit_metrics(agu)
        print(f"{pname:>6s} | {val:5.2f} | {gm_d7:6.2f} | {ag_d7:6.2f} | {ag_sc['Crossroads']:6.2f} | {ag_sc['Railway Inspection']:6.2f} | {ag_sc['Vehicle Roundabout']:6.2f} || {ag_up:6.2f} | {ag_u44:6.2f}")
        e3_rows.append(dict(param=pname, value=val, tau=tau, T=T, w_max=wm,
                            gm_drone_macro7=gm_d7, ag_drone_macro7=ag_d7, ag_drone_ap=ag_dap,
                            ag_crossroads=ag_sc["Crossroads"], ag_railway=ag_sc["Railway Inspection"],
                            ag_vehicle=ag_sc["Vehicle Roundabout"], ag_uit_pooled=ag_up, ag_uit_44vid=ag_u44))

with open(os.path.join(OUT, "e3_gate_sensitivity.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(e3_rows[0].keys()))
    w.writeheader(); w.writerows(e3_rows)

# =====================================================================
# E4: DUAL-MAX 2x2x2 FACTORIAL ABLATION (A1-A8) + 20,000x BOOTSTRAP
# =====================================================================
d_ys_list = [y[::16] for y in d_y_list]
d_raw_events = [(vi, st_f, ed_f) for vi, yv in enumerate(d_y_list) for st_f, ed_f in extract_events(yv)]
u_events = [(vi, st_f, ed_f, st_f == 0) for vi, yv in enumerate(u_y_list) for st_f, ed_f in extract_events(yv)]

d_8 = build_8factor_scores(d_gq_list, d_sq_list, stride=16, beta=0.05, delta=2.0)
u_8 = build_8factor_scores(u_gq_list, u_sq_list, stride=1,  beta=0.05, delta=2.0)

e4_rows = []
u_res_10 = {}
d_res_10 = {}
print("\n================ E4: DUAL-MAX 8-FACTOR ABLATION (A1-A8) ================")
for B in (5.0, 10.0, 20.0):
    print(f"\n--- Budget <= {B:.1f} FA/1k ---")
    print(f"{'ID':>3s} | {'D_T05':>5s} {'D_R1s':>5s} {'D_Det':>5s} {'D_NT':>4s} {'D_Med':>5s} {'D_FPo':>5s} || {'U_Det':>5s} {'U_NT':>4s} {'U_R1s':>5s} {'U_mDet':>6s} {'U_mNT':>5s} {'U_mR1':>5s} {'U_mR5':>5s} {'U_FPo':>5s}")
    for aid in ["A1","A2","A3","A4","A5","A6","A7","A8"]:
        dr = eval_drone_head(d_ys_list, d_raw_events, d_8[aid], B)
        ur = eval_uit_head(u_y_list, u_events, u_8[aid], B)
        if B == 10.0:
            d_res_10[aid] = dr
            u_res_10[aid] = ur
        print(f"{aid:>3s} | {dr['t05']:2d}/26 {dr['r1']:2d}/26 {dr['det']:2d}/26 {dr['new_trig']:4d} {dr['medd']:5.2f} {dr['fp_ons']:5d} || "
              f"{ur['det']:5d} {ur['new_trig']:4d} {ur['r1_all']:5d} {ur['mid_det']:6d} {ur['mid_new_trig']:5d} {ur['r1_mid']:5d} {ur['r5_mid']:5d} {ur['fp_ons']:5d}")
        e4_rows.append(dict(budget=B, id=aid,
                            d_thr=dr["thr"], d_fa1k=dr["fa1k"], d_fp_ons=dr["fp_ons"], d_t05=dr["t05"],
                            d_r1=dr["r1"], d_det=dr["det"], d_new_trig=dr["new_trig"], d_medd=dr["medd"],
                            u_thr=ur["thr"], u_fa1k=ur["fa1k"], u_fp_ons=ur["fp_ons"], u_det=ur["det"],
                            u_new_trig=ur["new_trig"], u_r1_all=ur["r1_all"], u_mid_det=ur["mid_det"],
                            u_mid_new_trig=ur["mid_new_trig"], u_r1_mid=ur["r1_mid"], u_r5_mid=ur["r5_mid"]))

with open(os.path.join(OUT, "e4_dualmax_8factor.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(e4_rows[0].keys()))
    w.writeheader(); w.writerows(e4_rows)

# 20,000x Video-Level Paired Bootstrap (seed=1219) on UIT-ADrone 10 FA/1k for all 12 contrasts + interaction
rng = np.random.default_rng(1219)
n_vids = len(u_y_list)
# Per-video numerator & denominator arrays
vid_tot = np.zeros(n_vids, dtype=np.int64)
vid_det = {aid: np.zeros(n_vids, dtype=np.int64) for aid in u_res_10}
for aid, ur in u_res_10.items():
    for vi, is_f0, det_f, r1_f, r5_f, nt_f in ur["ev_flags"]:
        if aid == "A1":
            vid_tot[vi] += 1
        vid_det[aid][vi] += det_f

ev_vids = np.where(vid_tot > 0)[0]
boot_idx = rng.integers(0, len(ev_vids), size=(20000, len(ev_vids)))
boot_den = vid_tot[ev_vids][boot_idx].sum(axis=1).astype(np.float64)
boot_rate = {aid: 100.0 * vid_det[aid][ev_vids][boot_idx].sum(axis=1) / boot_den for aid in u_res_10}

contrasts = [
    ("IndepBase", "A2-A1", "A2", "A1"), ("IndepBase", "A8-A7", "A8", "A7"),
    ("IndepBase", "A4-A3", "A4", "A3"), ("IndepBase", "A6-A5", "A6", "A5"),
    ("EqualScale","A4-A2", "A4", "A2"), ("EqualScale","A8-A6", "A8", "A6"),
    ("EqualScale","A3-A1", "A3", "A1"), ("EqualScale","A7-A5", "A7", "A5"),
    ("MaxVsMean", "A8-A4", "A8", "A4"), ("MaxVsMean", "A6-A2", "A6", "A2"),
    ("MaxVsMean", "A5-A1", "A5", "A1"), ("MaxVsMean", "A7-A3", "A7", "A3"),
]
print("\n--- E4 UIT-ADrone Full-Event Coverage Contrasts @ 10 FA/1k (20,000x Video Bootstrap, pp) ---")
c_rows = []
for grp, cname, a, b in contrasts:
    obs_cnt = u_res_10[a]["det"] - u_res_10[b]["det"]
    obs_pp  = 100.0 * obs_cnt / 629.0
    diffs   = boot_rate[a] - boot_rate[b]
    lo, hi  = np.percentile(diffs, [2.5, 97.5])
    print(f"  {grp:10s} | {cname:5s} | dDet={obs_cnt:+4d} | dCov={obs_pp:+6.2f} pp | 95% CI [{lo:+6.2f}, {hi:+6.2f}]")
    c_rows.append(dict(factor=grp, contrast=cname, diff_events=obs_cnt, diff_pp=obs_pp, ci_lo=lo, ci_hi=hi))

inter_obs = ((u_res_10["A8"]["det"] - u_res_10["A7"]["det"]) - (u_res_10["A4"]["det"] - u_res_10["A3"]["det"])) * 100.0 / 629.0
inter_boot = (boot_rate["A8"] - boot_rate["A7"]) - (boot_rate["A4"] - boot_rate["A3"])
ilo, ihi = np.percentile(inter_boot, [2.5, 97.5])
print(f"  Interact   | (A8-A7)-(A4-A3) | dCov={inter_obs:+6.2f} pp | 95% CI [{ilo:+6.2f}, {ihi:+6.2f}]")
c_rows.append(dict(factor="Interaction", contrast="(A8-A7)-(A4-A3)", diff_events="", diff_pp=inter_obs, ci_lo=ilo, ci_hi=ihi))

with open(os.path.join(OUT, "e4_bootstrap_contrasts.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(c_rows[0].keys()))
    w.writeheader(); w.writerows(c_rows)

# =====================================================================
# E5: BASELINE HYPERPARAMETER SENSITIVITY (beta, delta) @ 10 FA/1k
# =====================================================================
print("\n================ E5: BASELINE SENSITIVITY (beta, delta) @ 10 FA/1k ================")
e5_rows = []
print(f"{'Param':>6s} | {'Val':>5s} | {'A1_DT05':>7s} {'A8_DT05':>7s} {'A8_DR1s':>7s} || {'A1_UDet':>7s} {'A8_UDet':>7s} {'A8_UFPo':>7s} {'A8_mR1s':>7s}")
for pname, vals in [("beta", [0.01, 0.03, 0.05, 0.10, 0.20]), ("delta", [0.5, 1.0, 2.0, 3.0, 5.0])]:
    for val in vals:
        beta  = val if pname == "beta"  else 0.05
        delta = val if pname == "delta" else 2.0
        d_s = build_8factor_scores(d_gq_list, d_sq_list, stride=16, beta=beta, delta=delta)
        u_s = build_8factor_scores(u_gq_list, u_sq_list, stride=1,  beta=beta, delta=delta)
        d1 = eval_drone_head(d_ys_list, d_raw_events, d_s["A1"], 10.0)
        d8 = eval_drone_head(d_ys_list, d_raw_events, d_s["A8"], 10.0)
        u1 = eval_uit_head(u_y_list, u_events, u_s["A1"], 10.0)
        u8 = eval_uit_head(u_y_list, u_events, u_s["A8"], 10.0)
        print(f"{pname:>6s} | {val:5.2f} | {d1['t05']:4d}/26 {d8['t05']:4d}/26 {d8['r1']:4d}/26 || {u1['det']:7d} {u8['det']:7d} {u8['fp_ons']:7d} {u8['r1_mid']:7d}")
        e5_rows.append(dict(param=pname, value=val, beta=beta, delta=delta,
                            a1_d_t05=d1["t05"], a8_d_t05=d8["t05"], a8_d_r1=d8["r1"], a8_d_det=d8["det"],
                            a1_u_det=u1["det"], a8_u_det=u8["det"], a8_u_fp_ons=u8["fp_ons"], a8_u_r1_mid=u8["r1_mid"]))

with open(os.path.join(OUT, "e5_baseline_sensitivity.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(e5_rows[0].keys()))
    w.writeheader(); w.writerows(e5_rows)

print("\nALL STAGE 1 RESULTS SAVED TO:", OUT)
