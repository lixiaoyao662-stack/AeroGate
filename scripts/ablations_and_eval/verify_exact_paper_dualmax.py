import numpy as np
from test_dual_alert_head import (
    d_y_list, d_gq_list, d_sq_list, d_s30q_list,
    u_y_list, u_gq_list, u_sq_list, u_s30q_list,
    eval_early, extract_events
)

def paper_causal_jump(s, beta=0.05, g=1.0, clip_hi=2.0):
    out = np.zeros_like(s, dtype=np.float32)
    mu = 0.0
    for t in range(len(s)):
        out[t] = float(s[t]) - g * mu
        mu = (1.0 - beta) * mu + beta * min(float(s[t]), mu + clip_hi)
    return out

def make_exact(gq_list, sq_list, s30q_list, mode, gamma=0.70, stride=16):
    out = []
    for gq, sq, s30q in zip(gq_list, sq_list, s30q_list):
        gs, ss, s3s = gq[::stride], sq[::stride], s30q[::stride]
        full = np.zeros_like(gq)
        if mode == "gate":
            full[::stride] = paper_causal_jump(gs)
        elif mode == "s30_lin":
            full[::stride] = paper_causal_jump(s3s)
        elif mode == "dual":
            full[::stride] = np.maximum(paper_causal_jump(gs), gamma * paper_causal_jump(ss))
        out.append(full)
    return out

def eval_uit(s_list, B):
    norm_s = np.concatenate([s[y == 0] for y, s in zip(u_y_list, s_list)])
    n_norm = len(norm_s)
    max_fa = int(np.floor(B * n_norm / 1000.0))
    s_sorted = np.sort(norm_s)[::-1]
    thr = float(s_sorted[max_fa])
    while np.sum(norm_s > thr) > max_fa:
        thr = np.nextafter(thr, np.float32(np.inf))
    r1 = r5 = det = tot = 0
    delays = []
    for yv, sv in zip(u_y_list, s_list):
        for st, ed in extract_events(yv):
            tot += 1
            hits = np.where(sv[st:ed+1] > thr)[0]
            if len(hits) > 0:
                det += 1
                ds_sec = int(hits[0]) / 6.0
                delays.append(ds_sec)
                if ds_sec <= 1.0 + 1e-9: r1 += 1
                if ds_sec <= 5.0 + 1e-9: r5 += 1
    medd = float(np.median(delays)) if delays else float("nan")
    return r1, r5, det, tot, medd

configs = [
    ("Gate-only (Paper Jump)", "gate", 0.0),
    ("S30 Linear (Paper Jump)", "s30_lin", 0.0),
    ("Dual-Max (gamma=0.50)", "dual", 0.50),
    ("Dual-Max (gamma=0.60)", "dual", 0.60),
    ("Dual-Max (gamma=0.70)", "dual", 0.70),
    ("Dual-Max (gamma=0.75)", "dual", 0.75),
    ("Dual-Max (gamma=0.80)", "dual", 0.80),
    ("Dual-Max (gamma=0.85)", "dual", 0.85),
    ("Dual-Max (gamma=1.00)", "dual", 1.00),
]

for B in (5.0, 10.0, 20.0):
    print(f"\n================ EXACT PAPER CLIPPED-EMA JUMP @ <= {B:.1f} FA/1k ================")
    print(f"{'Method':25s} | {'Drone T0-5':>12s} | {'<=1s':>5s} | {'D_Det':>5s} | {'D_Med':>6s} || {'UIT R@1s':>10s} | {'UIT R@5s':>10s} | {'U_Det':>7s} | {'U_Med':>6s}")
    print("-" * 105)
    for label, mode, g in configs:
        ds = make_exact(d_gq_list, d_sq_list, d_s30q_list, mode, g, stride=16)
        dr = eval_early(d_y_list, ds, budgets=(B,), dt=16/30.0, stride=16)[B]
        us = make_exact(u_gq_list, u_sq_list, u_s30q_list, mode, g, stride=1)
        ur1, ur5, udet, utot, umed = eval_uit(us, B)
        print(f"{label:25s} | {dr[1]:2d}/{dr[4]}({100*dr[1]/dr[4]:4.1f}%) | {dr[2]:2d}/26 | {dr[3]:2d}/26 | {dr[5]:5.2f}s || {ur1:3d}({100*ur1/utot:4.1f}%) | {ur5:3d}({100*ur5/utot:4.1f}%) | {udet:3d}/629 | {umed:5.2f}s")
