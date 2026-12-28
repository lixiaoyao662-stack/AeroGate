import numpy as np
from test_dual_alert_head import (
    d_y_list, d_gq_list, d_sq_list,
    u_y_list, u_gq_list, u_sq_list,
    causal_jump, eval_early, extract_events
)

gammas = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 1.00]

def make_dual(gq_list, sq_list, gamma, stride):
    out = []
    for gq, sq in zip(gq_list, sq_list):
        gs, ss = gq[::stride], sq[::stride]
        ag = gs + causal_jump(gs, 0.10, 1)
        as_ = ss + causal_jump(ss, 0.10, 1)
        full = np.zeros_like(gq)
        full[::stride] = np.maximum(ag, gamma * as_)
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

print("================ GAMMA SYMMETRIC SENSITIVITY (<= 10.0 FA/1k) ================")
print(f"{'gamma':>6s} | {'Drone T0-5':>12s} | {'<=1s':>5s} | {'D_Det':>5s} | {'D_Med':>6s} || {'UIT R@1s':>10s} | {'UIT R@5s':>10s} | {'U_Det':>7s} | {'U_Med':>6s}")
print("-" * 92)
for g in gammas:
    ds = make_dual(d_gq_list, d_sq_list, g, stride=16)
    dr = eval_early(d_y_list, ds, budgets=(10.0,), dt=16/30.0, stride=16)[10.0]
    us = make_dual(u_gq_list, u_sq_list, g, stride=1)
    ur1, ur5, udet, utot, umed = eval_uit(us, 10.0)
    print(f"{g:6.2f} | {dr[1]:2d}/{dr[4]}({100*dr[1]/dr[4]:4.1f}%) | {dr[2]:2d}/26 | {dr[3]:2d}/26 | {dr[5]:5.2f}s || {ur1:3d}({100*ur1/utot:4.1f}%) | {ur5:3d}({100*ur5/utot:4.1f}%) | {udet:3d}/629 | {umed:5.2f}s")

print("\n================ GAMMA SYMMETRIC SENSITIVITY (<= 20.0 FA/1k) ================")
print(f"{'gamma':>6s} | {'Drone T0-5':>12s} | {'<=1s':>5s} | {'D_Det':>5s} | {'D_Med':>6s} || {'UIT R@1s':>10s} | {'UIT R@5s':>10s} | {'U_Det':>7s} | {'U_Med':>6s}")
print("-" * 92)
for g in gammas:
    ds = make_dual(d_gq_list, d_sq_list, g, stride=16)
    dr = eval_early(d_y_list, ds, budgets=(20.0,), dt=16/30.0, stride=16)[20.0]
    us = make_dual(u_gq_list, u_sq_list, g, stride=1)
    ur1, ur5, udet, utot, umed = eval_uit(us, 20.0)
    print(f"{g:6.2f} | {dr[1]:2d}/{dr[4]}({100*dr[1]/dr[4]:4.1f}%) | {dr[2]:2d}/26 | {dr[3]:2d}/26 | {dr[5]:5.2f}s || {ur1:3d}({100*ur1/utot:4.1f}%) | {ur5:3d}({100*ur5/utot:4.1f}%) | {udet:3d}/629 | {umed:5.2f}s")
