import os, csv
import numpy as np
from test_dual_alert_head import (
    u_y_list, u_gq_list, u_sq_list, u_files, extract_events
)

OUT = "outputs_paper_final/stage2_calibration"
os.makedirs(OUT, exist_ok=True)

def clipped_ema_baseline(x, beta=0.05, delta=2.0):
    mu_prev = np.zeros(len(x), dtype=np.float64)
    mu = 0.0
    for t in range(len(x)):
        mu_prev[t] = mu
        j = float(x[t]) - mu
        mu = mu + beta * min(j, delta)
    return mu_prev

def build_uit_heads(beta=0.05, delta=2.0):
    specs = [
        ("Gate-only", 1.0, 0.0, "indep",  "mean"),
        ("Recon-only",0.0, 1.0, "indep",  "mean"),
        ("A1",        0.7, 0.3, "shared", "mean"),
        ("A2",        0.7, 0.3, "indep",  "mean"),
        ("A3",        0.5, 0.5, "shared", "mean"),
        ("A4",        0.5, 0.5, "indep",  "mean"),
        ("A5",        0.7, 0.3, "shared", "max"),
        ("A6",        0.7, 0.3, "indep",  "max"),
        ("A7",        0.5, 0.5, "shared", "max"),
        ("A8",        0.5, 0.5, "indep",  "max"),
    ]
    out = {s[0]: [] for s in specs}
    for gq, sq in zip(u_gq_list, u_sq_list):
        G = gq.astype(np.float64)
        S = sq.astype(np.float64)
        J_G = G - clipped_ema_baseline(G, beta, delta)
        J_S = S - clipped_ema_baseline(S, beta, delta)
        mu_U_73 = clipped_ema_baseline(0.7 * G + 0.3 * S, beta, delta)
        mu_U_55 = clipped_ema_baseline(0.5 * G + 0.5 * S, beta, delta)
        for name, a, b, bm, am in specs:
            if name == "Gate-only":
                sc = J_G
            elif name == "Recon-only":
                sc = J_S
            else:
                if bm == "shared":
                    mu_U = mu_U_73 if abs(a - 0.7) < 1e-6 else mu_U_55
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

def count_fp_onsets(y_bin, alert_bin):
    fp = (y_bin == 0) & (alert_bin == 1)
    if len(fp) == 0: return 0
    return int(np.sum(fp[1:] & (~fp[:-1])) + (1 if fp[0] else 0))

# Deterministic 5-fold video-level split (51 videos -> folds of 11, 10, 10, 10, 10)
n_vids = len(u_y_list)
rng = np.random.default_rng(2026)
perm = rng.permutation(n_vids)
folds = np.array_split(perm, 5)
print(f"UIT-ADrone 5-Fold Cross-Video Calibration Split ({n_vids} videos): fold sizes = {[len(f) for f in folds]}")

heads = build_uit_heads()
u_events = [(vi, st_f, ed_f, st_f == 0) for vi, yv in enumerate(u_y_list) for st_f, ed_f in extract_events(yv)]

rows = []
for B in (5.0, 10.0, 20.0):
    print(f"\n================ UIT-ADRONE 5-FOLD HELD-OUT VIDEO CALIBRATION (Target {B:.0f} FA/1k) ================")
    print(f"{'Method':10s} | {'ObsFA/1k':>8s} {'FoldSD':>6s} | {'FP_dec':>6s} {'FP_ons':>6s} | {'Det':>4s} {'NT':>4s} {'R@1s':>4s} | {'mDet':>4s} {'mNT':>4s} {'mR1':>4s} {'mR5':>4s}")
    for mname, ss_list in heads.items():
        # For each video vi, determine its frozen threshold from the 4 OTHER folds
        vid_thr = np.zeros(n_vids, dtype=np.float64)
        fold_fa1k = []
        total_fp_dec = total_norm = total_fp_ons = 0
        for fi, test_idx in enumerate(folds):
            test_set = set(int(i) for i in test_idx)
            cal_norm = np.concatenate([ss_list[i][u_y_list[i] == 0] for i in range(n_vids) if i not in test_set])
            thr = strict_thr_arr(cal_norm, B)
            f_fp = f_norm = 0
            for i in test_idx:
                vid_thr[i] = thr
                al = (ss_list[i] > thr).astype(int)
                y0 = (u_y_list[i] == 0)
                f_fp += int(np.sum(al[y0]))
                f_norm += int(np.sum(y0))
                total_fp_ons += count_fp_onsets(u_y_list[i], al)
            total_fp_dec += f_fp
            total_norm += f_norm
            fold_fa1k.append(1000.0 * f_fp / max(1, f_norm))
        obs_fa1k = 1000.0 * total_fp_dec / total_norm
        fold_sd = float(np.std(fold_fa1k))

        det = mid_det = nt = mid_nt = r1 = m_r1 = m_r5 = 0
        for vi, st_f, ed_f, is_f0 in u_events:
            thr = vid_thr[vi]
            al = (ss_list[vi] > thr)
            prev_al = np.concatenate([[False], al[:-1]])
            has_rise = int(np.any((al & (~prev_al))[st_f:ed_f+1]))
            nt += has_rise
            if not is_f0: mid_nt += has_rise
            hits = np.where(al[st_f:ed_f+1])[0]
            if len(hits) > 0:
                det += 1
                if not is_f0: mid_det += 1
                d_sec = int(hits[0]) / 6.0
                if d_sec <= 1.0 + 1e-9:
                    r1 += 1
                    if not is_f0: m_r1 += 1
                if (not is_f0) and d_sec <= 5.0 + 1e-9:
                    m_r5 += 1
        print(f"{mname:10s} | {obs_fa1k:8.2f} {fold_sd:6.2f} | {total_fp_dec:6d} {total_fp_ons:6d} | {det:4d} {nt:4d} {r1:4d} | {mid_det:4d} {mid_nt:4d} {m_r1:4d} {m_r5:4d}")
        rows.append(dict(target_fa1k=B, method=mname, obs_fa1k=obs_fa1k, fold_fa1k_sd=fold_sd,
                         fp_dec=total_fp_dec, norm_dec=total_norm, fp_ons=total_fp_ons,
                         det=det, new_trig=nt, r1_all=r1, mid_det=mid_det, mid_new_trig=mid_nt,
                         mid_r1=m_r1, mid_r5=m_r5))

with open(os.path.join(OUT, "uit_5fold_frozen_thr_calibration.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

print("\nSAVED:", os.path.join(OUT, "uit_5fold_frozen_thr_calibration.csv"))
