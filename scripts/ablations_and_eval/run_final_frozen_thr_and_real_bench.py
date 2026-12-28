import os, glob, re, time, json
import cv2, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

DATA_ROOT = "/root/autodl-tmp/uav_work/uav-paper1-early-vad/data/Drone-Anomaly/Drone-Anomaly"
nat_key = lambda s: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
dino = torch.hub.load(glob.glob(os.path.join(torch.hub.get_dir(), "*dinov2*"))[0], "dinov2_vits14", source="local").eval().to(device)

tf224 = T.Compose([T.Resize((224,224)), T.ToTensor(), T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])
tf518 = T.Compose([T.Resize((518,518)), T.ToTensor(), T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])

def restore_order(even_arr, odd_arr):
    x = np.empty(len(even_arr) + len(odd_arr), dtype=even_arr.dtype)
    x[0::2] = even_arr
    x[1::2] = odd_arr
    return x

def sig(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

def causal_jump(s, beta=0.05, gamma=1.0, clip_hi=2.0):
    out = np.zeros_like(s, dtype=np.float32); mu = 0.0
    for t in range(len(s)):
        out[t] = s[t] - gamma * mu
        mu = (1.0 - beta) * mu + beta * min(float(s[t]), mu + clip_hi)
    return out

@torch.inference_mode()
def build_tr_feats(paths, tf_fn, bs=32, need_cls=False):
    cs, ps = [], []
    for i in range(0, len(paths), bs):
        xs = [tf_fn(Image.fromarray(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))) for p in paths[i:i+bs]]
        d = dino.forward_features(torch.stack(xs).to(device))
        ps.append(F.normalize(d["x_norm_patchtokens"], dim=-1).half().cpu())
        if need_cls:
            cs.append(F.normalize(d["x_norm_clstoken"], dim=-1).half().cpu())
    return (torch.cat(cs, 0), torch.cat(ps, 0)) if need_cls else torch.cat(ps, 0)

@torch.inference_mode()
def score_global_batch(pt_gpu, bank_gpu, topk):
    sim = torch.matmul(pt_gpu, bank_gpu.T)
    dist = 1.0 - sim.max(dim=-1).values.float()
    tm = torch.topk(dist, k=topk, dim=-1).values.mean(dim=-1)
    q25 = torch.quantile(dist, 0.25, dim=-1)
    return tm.cpu().numpy(), (tm - q25).clamp(min=0.0).cpu().numpy()

@torch.inference_mode()
def build_vc_nb(tr_pt_h, rad=1):
    M = tr_pt_h.shape[0]; ksize = 2 * rad + 1
    x = tr_pt_h.to(device).view(M, 16, 16, 384).permute(0, 3, 1, 2)
    x = F.pad(x, (rad, rad, rad, rad), mode="replicate")
    return x.unfold(2, ksize, 1).unfold(3, ksize, 1).permute(0, 2, 3, 4, 5, 1).reshape(M, 256, ksize*ksize, 384).contiguous()

@torch.inference_mode()
def score_vc_and_r_train(tr_c_h, tr_p_h, tr_nb_h, kv=16, topk=8):
    M = tr_c_h.shape[0]
    kv_eff = min(kv, M - 1)
    sim_v = torch.matmul(tr_c_h, tr_c_h.T).float()
    sim_v.fill_diagonal_(-2.0)
    top_v = torch.topk(sim_v, k=kv_eff, dim=-1).indices
    con = np.zeros(M, dtype=np.float32)
    ron = np.zeros(M, dtype=np.float32)
    for i in range(M):
        idx = top_v[i]
        qi = tr_p_h[i]; qb = qi.view(256, 1, 384)
        dB = 1.0 - torch.matmul(qi, tr_p_h[idx].reshape(-1, 384).T).max(dim=-1).values.float()
        dD = 1.0 - torch.bmm(qb, tr_nb_h[idx].permute(1, 0, 2, 3).reshape(256, -1, 384).transpose(1, 2)).squeeze(1).max(dim=-1).values.float()
        tm = float(torch.topk(dD, k=topk).values.mean().item())
        con[i] = max(0.0, tm - float(torch.quantile(dD, 0.25).item()))
        ron[i] = float(torch.median(dB) / (torch.median(dD) + 1e-6))
    return con, ron

class Student2x2(nn.Module):
    def __init__(self, d=384, h=256):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(d, h, 3, 2, 1), nn.BatchNorm2d(h), nn.GELU())
        self.enc2 = nn.Sequential(nn.Conv2d(h, h, 3, 2, 1), nn.BatchNorm2d(h), nn.GELU())
        self.enc3 = nn.Sequential(nn.Conv2d(h, h, 3, 2, 1), nn.BatchNorm2d(h), nn.GELU())
        self.dec3 = nn.Sequential(nn.ConvTranspose2d(h, h, 4, 2, 1), nn.BatchNorm2d(h), nn.GELU())
        self.dec2 = nn.Sequential(nn.ConvTranspose2d(h, h, 4, 2, 1), nn.BatchNorm2d(h), nn.GELU())
        self.dec1 = nn.Sequential(nn.ConvTranspose2d(h, d, 4, 2, 1))
    def forward(self, x):
        f = x.transpose(1, 2).reshape(-1, 384, 16, 16)
        z = self.enc3(self.enc2(self.enc1(f)))
        out = self.dec1(self.dec2(self.dec3(z)))
        return F.normalize(out.reshape(-1, 384, 256).transpose(1, 2), dim=-1)

# 1) STRICTLY PRE-LOCKED FROZEN THRESHOLD EVALUATION (Drone-Anomaly, 7 scenes, 22 videos, 26 events)
aud = np.load("outputs_paper_final/audit/drone_all_branches_stride1.npz", allow_pickle=False)
r_test_all = np.load("outputs_paper_final/audit/drone_vram_r_onl_stride1.npz", allow_pickle=False)["r_onl"]
sc_arr, vid_arr, y_arr = aud["scene"], aud["video"], aud["y"].astype(int)
mq_test_all = 0.5 * (aud["zq2"] + aud["zq5"])
v_test_all = aud["v"]
w_test_all = 0.45 * sig((r_test_all - 0.78) / 0.03)
gate_q_test = (1.0 - w_test_all) * mq_test_all + w_test_all * v_test_all

scenes = sorted([d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d))])
rng = np.random.default_rng(42)
t0 = time.monotonic()

frozen_thrs = {}  # scene -> (thr_990, thr_995)
bike_pack = None

print("=== [1/2] CALIBRATING STRICTLY FROZEN THRESHOLDS ON NORMAL TRAIN VIDEOS (WITH restore_order FIX) ===")
for sc in scenes:
    sc_dir = os.path.join(DATA_ROOT, sc)
    tr_dirs = []
    for r, _, fs in os.walk(sc_dir):
        if any(f.lower().endswith((".jpg",".png",".jpeg")) for f in fs) and os.path.basename(os.path.dirname(r)) == "train":
            tr_dirs.append(r)
    tr_dirs.sort(key=nat_key)

    tr_paths, tr_vids = [], []
    for vi_t, td in enumerate(tr_dirs):
        imgs = sorted([f for f in os.listdir(td) if f.lower().endswith((".jpg",".png",".jpeg"))], key=nat_key)
        for k in range(0, len(imgs), 24):
            tr_paths.append(os.path.join(td, imgs[k]))
            tr_vids.append(vi_t)
    if len(tr_paths) > 360:
        step_s = max(1, len(tr_paths) // 360)
        tr_paths = tr_paths[::step_s][:360]
        tr_vids  = tr_vids[::step_s][:360]
    tr_vids = np.array(tr_vids)

    t_bk0 = time.monotonic()
    tr_c2, tr_p2 = build_tr_feats(tr_paths, tf224, bs=64, need_cls=True)
    tr_p5 = build_tr_feats(tr_paths, tf518, bs=16, need_cls=False)
    f2, f5 = tr_p2.reshape(-1, 384), tr_p5.reshape(-1, 384)
    b2_h = f2[rng.choice(len(f2), min(8192, len(f2)), replace=False)].to(device)
    b5_h = f5[rng.choice(len(f5), min(16384, len(f5)), replace=False)].to(device)
    tr_c2_h = tr_c2.to(device)
    tr_p2_h = tr_p2.to(device)
    tr_nb_h = build_vc_nb(tr_p2, rad=1)
    bk_sec = time.monotonic() - t_bk0

    # Even/odd cross-scoring with EXACT restore_order()!
    def tr_gstats_ordered(tr_pt, topk, cap):
        be, bo = tr_pt[0::2].reshape(-1, 384), tr_pt[1::2].reshape(-1, 384)
        be = be[rng.choice(len(be), min(cap, len(be)), replace=False)].to(device)
        bo = bo[rng.choice(len(bo), min(cap, len(bo)), replace=False)].to(device)
        r1, c1 = score_global_batch(tr_pt[0::2].to(device), bo, topk)
        r2, c2 = score_global_batch(tr_pt[1::2].to(device), be, topk)
        rr = restore_order(r1, r2)
        cc = restore_order(c1, c2)
        return rr, cc, float(rr.mean()), float(max(rr.std(), 1e-4)), float(cc.mean()), float(max(cc.std(), 1e-4))

    _, tr_q2, mu_r2, sd_r2, mu_q2, sd_q2 = tr_gstats_ordered(tr_p2, 8, 4096)
    _, tr_q5, mu_r5, sd_r5, mu_q5, sd_q5 = tr_gstats_ordered(tr_p5, 16, 8192)
    tr_vl, tr_ron = score_vc_and_r_train(tr_c2_h, tr_p2_h, tr_nb_h, kv=16, topk=8)
    mu_vl, sd_vl = float(tr_vl.mean()), float(max(tr_vl.std(), 1e-4))

    # Chronological deployment-order calibration on normal train videos
    zq2_tr = (tr_q2 - mu_q2) / sd_q2
    zq5_tr = (tr_q5 - mu_q5) / sd_q5
    zvl_tr = (tr_vl - mu_vl) / sd_vl
    w_tr = 0.45 * sig((tr_ron - 0.78) / 0.03)
    gq_tr = (1.0 - w_tr) * 0.5 * (zq2_tr + zq5_tr) + w_tr * zvl_tr

    # Run Causal Jump per normal train video (exact reset boundary!)
    jmp_tr = np.zeros_like(gq_tr)
    for vi_t in np.unique(tr_vids):
        m_v = (tr_vids == vi_t)
        jmp_tr[m_v] = causal_jump(gq_tr[m_v])

    t990 = float(np.quantile(jmp_tr, 0.990))
    t995 = float(np.quantile(jmp_tr, 0.995))
    frozen_thrs[sc] = (t990, t995)
    print(f"  {sc:24s} | train_M={len(tr_paths):3d} | bank_build={bk_sec:4.1f}s | thr990={t990:5.2f} | thr995={t995:5.2f}", flush=True)

    if sc == "Bike Roundabout":
        # Train real Student2x2 on Bike Roundabout for real-weights Batch=1 benchmark
        torch.manual_seed(42)
        stu = Student2x2().to(device)
        x_tr = tr_p2.float().to(device)
        opt = torch.optim.AdamW(stu.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)
        stu.train()
        for _ in range(60):
            perm = torch.randperm(len(x_tr), device=device)
            for i in range(0, len(x_tr), 64):
                xb = x_tr[perm[i:i+64]]
                loss = (1.0 - (stu(xb) * xb).sum(dim=-1)).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
        stu.eval()
        bike_pack = (b2_h.clone(), b5_h.clone(), tr_c2_h.clone(), tr_p2_h.clone(), tr_nb_h.clone(), stu,
                     (mu_q2, sd_q2, mu_q5, sd_q5, mu_vl, sd_vl), bk_sec)

# Replay test set with 100% FROZEN train-only thresholds (ZERO test-set threshold sweeping!)
vids, seen = [], set()
for sc, vd in zip(sc_arr, vid_arr):
    k = (str(sc), str(vd))
    if k not in seen:
        seen.add(k); vids.append((str(sc), str(vd), np.flatnonzero((sc_arr == sc) & (vid_arr == vd))))

for q_idx, q_name in [(0, "Train-Frozen Q99.0%"), (1, "Train-Frozen Q99.5%")]:
    tot_ns = tot_fa = tot_ev = t05 = r1s = r5s = det = pre = 0
    delays_gt = []
    for sc, vd, idx in vids:
        thr = frozen_thrs[sc][q_idx]
        y_full = y_arr[idx]
        s16 = causal_jump(gate_q_test[idx][::16])
        y16 = y_full[::16]
        al16 = (s16 >= thr)
        tot_ns += int((y16 == 0).sum())
        tot_fa += int(al16[y16 == 0].sum())

        # Extract true annotation-onset events (frame-level)
        in_e, st_f = False, 0
        evs_f = []
        for f_i, yv in enumerate(y_full):
            if yv == 1 and not in_e: in_e, st_f = True, f_i
            elif yv == 0 and in_e: in_e = False; evs_f.append((st_f, f_i - 1))
        if in_e: evs_f.append((st_f, len(y_full) - 1))

        for a_f, b_f in evs_f:
            tot_ev += 1
            first_step = (a_f + 15) // 16
            last_step = b_f // 16
            if first_step > last_step: continue
            if first_step > 0 and al16[first_step - 1]: pre += 1; continue
            hit = next((t for t in range(first_step, last_step + 1) if al16[t]), None)
            if hit is not None:
                det += 1
                d_step = hit - first_step
                d_gt_sec = (hit * 16 - a_f) / 30.0
                delays_gt.append(d_gt_sec)
                if d_step <= 5: t05 += 1
                if d_gt_sec <= 1.0 + 1e-6: r1s += 1
                if d_gt_sec <= 5.0 + 1e-6: r5s += 1

    fa1k = tot_fa / max(1, tot_ns) * 1000.0
    norm_h = (tot_ns * 16.0 / 30.0) / 3600.0
    med_gt = float(np.median(delays_gt)) if delays_gt else float("nan")
    print(f"\n  [{q_name} (ZERO Test Sweeping, VRAM-Gate Q25+Jump)]")
    print(f"    Real Test FA: {tot_fa}/{tot_ns} ({fa1k:.2f}/1k, {tot_fa/norm_h:.1f}/h) | T0-5={t05}/{tot_ev} ({t05/tot_ev*100:.1f}%) | R@1s={r1s}/{tot_ev} | R@5s={r5s}/{tot_ev} | Det={det}/{tot_ev} | Miss={tot_ev-det-pre} | Pre={pre} | GT-Onset MedD={med_gt:.2f}s")

# 2) REAL-BANK, REAL-WEIGHTS BATCH=1 BENCHMARK (Bike Roundabout actual bank + trained Student2x2)
print("\n=== [2/2] REAL-BANK, REAL-WEIGHTS BATCH=1 BENCHMARK (RTX 4080 SUPER, 200 Real Frames) ===")
b2_h, b5_h, tr_c2_h, tr_p2_h, tr_nb_h, stu, (mu_q2, sd_q2, mu_q5, sd_q5, mu_vl, sd_vl), bk_sec = bike_pack
base_mib = (b2_h.numel() + b5_h.numel() + tr_c2_h.numel() + tr_p2_h.numel()) * 2 / (1024**2)
nb_mib   = tr_nb_h.numel() * 2 / (1024**2)
p_frozen = sum(p.numel() for p in dino.parameters()) / 1e6
p_train  = sum(p.numel() for p in stu.parameters()) / 1e6

MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
test_imgs = sorted(glob.glob(os.path.join(DATA_ROOT, "Bike Roundabout/**/test/**/*.jpg"), recursive=True), key=nat_key)[:230]
if len(test_imgs) < 230:
    test_imgs = sorted(glob.glob(os.path.join(DATA_ROOT, "Bike Roundabout/**/test/**/*.*"), recursive=True), key=nat_key)[:230]

def bench_real(use_stu):
    torch.cuda.reset_peak_memory_stats()
    g_ms, e_ms = [], []
    mu_j = 0.0
    with torch.inference_mode():
        for i, p in enumerate(test_imgs):
            te0 = time.perf_counter()
            im = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            x2 = (torch.from_numpy(cv2.resize(im, (224, 224))).to(device).permute(2,0,1).unsqueeze(0).float()/255.0 - MEAN)/STD
            x5 = (torch.from_numpy(cv2.resize(im, (518, 518))).to(device).permute(2,0,1).unsqueeze(0).float()/255.0 - MEAN)/STD
            torch.cuda.synchronize(); tg0 = time.perf_counter()

            d2 = dino.forward_features(x2)
            c2 = F.normalize(d2["x_norm_clstoken"], dim=-1).half()
            pt2 = F.normalize(d2["x_norm_patchtokens"], dim=-1).half()
            pt5 = F.normalize(dino.forward_features(x5)["x_norm_patchtokens"], dim=-1).half()

            dist2 = 1.0 - torch.matmul(pt2, b2_h.T).max(dim=-1).values.float()
            dist5 = 1.0 - torch.matmul(pt5, b5_h.T).max(dim=-1).values.float()
            q2 = max(0.0, float((torch.topk(dist2, 8, dim=-1).values.mean() - torch.quantile(dist2, 0.25)).item()))
            q5 = max(0.0, float((torch.topk(dist5, 16, dim=-1).values.mean() - torch.quantile(dist5, 0.25)).item()))

            top_idx = torch.topk(torch.matmul(c2, tr_c2_h.T).float(), k=16, dim=-1).indices[0]
            qi = pt2[0]; qb = qi.view(256, 1, 384)
            dB = 1.0 - torch.matmul(qi, tr_p2_h[top_idx].reshape(-1, 384).T).max(dim=-1).values.float()
            dD = 1.0 - torch.bmm(qb, tr_nb_h[top_idx].permute(1,0,2,3).reshape(256, -1, 384).transpose(1,2)).squeeze(1).max(dim=-1).values.float()
            r_t = float(torch.median(dB) / (torch.median(dD) + 1e-6))
            vl = max(0.0, float((torch.topk(dD, 8).values.mean() - torch.quantile(dD, 0.25)).item()))

            zq2, zq5, zvl = (q2 - mu_q2)/sd_q2, (q5 - mu_q5)/sd_q5, (vl - mu_vl)/sd_vl
            wv = 0.45 / (1.0 + np.exp(-np.clip((r_t - 0.78)/0.03, -20, 20)))
            sc = (1.0 - wv) * 0.5 * (zq2 + zq5) + wv * zvl
            if use_stu:
                pf = pt2.float()
                err = 1.0 - (stu(pf) * pf).sum(dim=-1)
                qs = max(0.0, float((torch.topk(err, 8, dim=-1).values.mean() - torch.quantile(err, 0.25)).item()))
                sc = 0.7 * sc + 0.3 * qs
            jmp = sc - mu_j
            mu_j = 0.95 * mu_j + 0.05 * min(sc, mu_j + 2.0)

            torch.cuda.synchronize(); tg1 = time.perf_counter()
            if i >= 30:
                g_ms.append((tg1 - tg0) * 1000.0)
                e_ms.append((tg1 - te0) * 1000.0)
    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
    return np.median(g_ms), np.mean(g_ms), np.percentile(g_ms, 95), np.median(e_ms), np.mean(e_ms), np.percentile(e_ms, 95), peak_mib

print(f"  Params: Frozen={p_frozen:.2f}M + Trainable={p_train:.2f}M (Total={p_frozen+p_train:.2f}M)")
print(f"  Memory: Base Bank={base_mib:.1f} MiB | Unfolded 3x3 Nb={nb_mib:.1f} MiB | Bike Bank Build={bk_sec:.1f}s")
for name, flag in [("VRAM-Gate (22.06M, Real Bank)", False), ("VRAM-Gate-S30 (27.80M, Real Bank)", True)]:
    gp50, gm, gp95, ep50, em, ep95, pk = bench_real(flag)
    print(f"  {name:34s} | GPU P50={gp50:5.2f} Mean={gm:5.2f} P95={gp95:5.2f}ms ({1000/gm:5.1f} FPS) | E2E P50={ep50:5.2f} Mean={em:5.2f} P95={ep95:5.2f}ms ({1000/em:5.1f} FPS) | Peak={pk:.0f} MiB")
