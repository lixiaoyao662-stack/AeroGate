import os, re, glob, json, time
from collections import Counter
import cv2, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
t0 = time.monotonic()
nat_key = lambda p: [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', os.path.basename(p))]
frame_num = lambda p: int(re.findall(r'\d+', os.path.basename(p))[-1])

# 0) Protocol audit: exact binary y==1 count, filename step (FPS), 629 vs 548 reconciliation
test_root = "/root/autodl-tmp/uav_work/UIT-ADrone/test/frames"
cache_files = sorted(glob.glob("outputs_paper_final/uit_adrone_cache/*.npz"))
step_cnt = Counter()
tot_n = tot_y1 = n_ev_raw = n_ev_16 = n_f0 = 0
max_ds_diff = 0.0
meta_vids = []

for cf in cache_files:
    vname = os.path.splitext(os.path.basename(cf))[0]
    d = np.load(cf)
    fs = sorted(glob.glob(os.path.join(test_root, vname, "*.jpg")) + glob.glob(os.path.join(test_root, vname, "*.png")), key=nat_key)
    n = min(len(fs), len(d["y"]), len(d["ds"]))
    fs = fs[:n]
    y = d["y"][:n].astype(np.uint8)
    ds = d["ds"][:n].astype(np.float32)
    al = d["al"][:n].astype(np.float32)
    r2 = d["r2"][:n].astype(np.float32)
    r5 = d["r5"][:n].astype(np.float32)
    vl = d["vl"][:n].astype(np.float32)
    max_ds_diff = max(max_ds_diff, float(np.max(np.abs(0.375*r2 + 0.375*r5 + 0.25*vl - ds))))
    tot_n += n; tot_y1 += int((y == 1).sum())
    if len(fs) >= 2:
        fns = [frame_num(p) for p in fs[:min(200, len(fs))]]
        diffs = [fns[i+1] - fns[i] for i in range(len(fns)-1) if fns[i+1] > fns[i]]
        if diffs: step_cnt[int(np.median(diffs))] += 1
    # Count raw events vs stride=16 events
    in_e = False
    for t, yv in enumerate(y):
        if yv == 1 and not in_e:
            in_e = True; n_ev_raw += 1
            if t == 0: n_f0 += 1
        elif yv == 0 and in_e: in_e = False
    in_e = False
    for yv in y[::16]:
        if yv == 1 and not in_e: in_e = True; n_ev_16 += 1
        elif yv == 0 and in_e: in_e = False
    meta_vids.append((vname, fs, y, r2, r5, vl, ds, al))

dom_step = step_cnt.most_common(1)[0][0] if step_cnt else 5
eff_fps = 30.0 / dom_step
print(f"=== [0/3] UIT-ADRONE PROTOCOL AUDIT ({len(meta_vids)} videos) ===")
print(f"  Total Frames     : {tot_n:,} | Binary (y==1) Frames: {tot_y1:,} ({tot_y1/tot_n*100:.2f}%)")
print(f"  Filename Step    : {dict(step_cnt)} -> EffFPS = 30/{dom_step} = {eff_fps:.1f} FPS")
print(f"  Events Check     : Raw contiguous = {n_ev_raw} (start_f0={n_f0}) | Stride=16 = {n_ev_16} (diff={n_ev_raw - n_ev_16})")
print(f"  Cache Formula Err: max|0.375*r2+0.375*r5+0.25*vl - ds| = {max_ds_diff:.6f}", flush=True)

# 1) Load bank & train Student2x2 (15s)
bank = torch.load("outputs_paper_final/uit_adrone_dsvcpm_bank.pt", map_location="cpu", weights_only=False)
tr_c2_h = bank["tr_c2_h"].half().to(device)
tr_p2_h = bank["tr_p2_h"].half().to(device)
M = tr_p2_h.shape[0]
x_nb = tr_p2_h.view(M, 16, 16, 384).permute(0, 3, 1, 2)
x_nb = F.pad(x_nb, (1, 1, 1, 1), mode="replicate")
tr_nb_h = x_nb.unfold(2, 3, 1).unfold(3, 3, 1).permute(0, 2, 3, 4, 5, 1).reshape(M, 256, 9, 384).contiguous()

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

torch.manual_seed(42)
stu = Student2x2().to(device)
tr_f = tr_p2_h.float()
opt = torch.optim.AdamW(stu.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)
stu.train()
for _ in range(60):
    perm = torch.randperm(len(tr_f), device=device)
    for i in range(0, len(tr_f), 64):
        xb = tr_f[perm[i:i+64]]
        loss = (1.0 - (stu(xb) * xb).sum(dim=-1)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    sched.step()
stu.eval()
with torch.inference_mode():
    sm_l, sq_l = [], []
    for i in range(0, len(tr_f), 128):
        xb = tr_f[i:i+128]
        err = 1.0 - (stu(xb) * xb).sum(dim=-1)
        sm_l.append(err.mean(dim=-1).cpu().numpy())
        sq_l.append((torch.topk(err, 8, dim=-1).values.mean(dim=-1) - torch.quantile(err, 0.25, dim=-1)).clamp(min=0.0).cpu().numpy())
tr_m, tr_q = np.concatenate(sm_l), np.concatenate(sq_l)
mu_m, sd_m = float(tr_m.mean()), float(max(tr_m.std(), 1e-4))
mu_q, sd_q = float(tr_q.mean()), float(max(tr_q.std(), 1e-4))
print(f"[1/3] Ready bank ({M} ref frames) & Student2x2 in {time.monotonic()-t0:.1f}s", flush=True)

# 2) Fast 8-worker DataLoader across ALL 147,005 frames (224x224 only -> ~8 min!)
class ImgDS(Dataset):
    def __init__(self, paths): self.paths = paths
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        im = cv2.imread(self.paths[i])
        im = cv2.cvtColor(cv2.resize(im, (224, 224)), cv2.COLOR_BGR2RGB)
        return torch.from_numpy(im).permute(2, 0, 1)

all_paths = [p for _, fs, *_ in meta_vids for p in fs]
dl = DataLoader(ImgDS(all_paths), batch_size=128, shuffle=False, num_workers=8, pin_memory=True, prefetch_factor=4)
dino = torch.hub.load(glob.glob(os.path.join(torch.hub.get_dir(), "*dinov2*"))[0], "dinov2_vits14", source="local").eval().to(device)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

r_onl_all = np.zeros(len(all_paths), np.float32)
stu_m_all = np.zeros(len(all_paths), np.float32)
stu_q_all = np.zeros(len(all_paths), np.float32)

pos = 0
with torch.inference_mode():
    for bi, xb in enumerate(dl):
        bs = xb.shape[0]
        x = (xb.to(device, non_blocking=True).float() / 255.0 - MEAN) / STD
        with torch.amp.autocast('cuda'):
            out = dino.forward_features(x)
            c = F.normalize(out["x_norm_clstoken"], dim=-1).half()
            pt = F.normalize(out["x_norm_patchtokens"], dim=-1).half()
            pt_f = pt.float()
            err = 1.0 - (stu(pt_f) * pt_f).sum(dim=-1)
            sm = err.mean(dim=-1).cpu().numpy()
            sq = (torch.topk(err, 8, dim=-1).values.mean(dim=-1) - torch.quantile(err, 0.25, dim=-1)).clamp(min=0.0).cpu().numpy()
        sim_v = torch.matmul(c, tr_c2_h.T).float()
        top_idx = torch.topk(sim_v, k=16, dim=-1).indices
        ro = np.zeros(bs, np.float32)
        for i in range(bs):
            qi = pt[i]; qb = qi.view(256, 1, 384); idx = top_idx[i]
            dB = 1.0 - torch.matmul(qi, tr_p2_h[idx].reshape(-1, 384).T).max(dim=-1).values.float()
            dD = 1.0 - torch.bmm(qb, tr_nb_h[idx].permute(1, 0, 2, 3).reshape(256, -1, 384).transpose(1, 2)).squeeze(1).max(dim=-1).values.float()
            ro[i] = float(torch.median(dB) / (torch.median(dD) + 1e-6))
        r_onl_all[pos:pos+bs] = ro
        stu_m_all[pos:pos+bs] = (sm - mu_m) / sd_m
        stu_q_all[pos:pos+bs] = (sq - mu_q) / sd_q
        pos += bs
        if (bi + 1) % 200 == 0 or pos == len(all_paths):
            print(f"  [2/3] {pos:,}/{len(all_paths):,} frames | mean_r={r_onl_all[:pos].mean():.3f} ({(time.monotonic()-t0)/60:.1f}m)", flush=True)

# 3) Unified Frame-Level Matrix (ALL 147,005 frames, locked tau=0.78!)
Y = np.concatenate([x[2] for x in meta_vids]).astype(int)
R2 = np.concatenate([x[3] for x in meta_vids])
R5 = np.concatenate([x[4] for x in meta_vids])
VL = np.concatenate([x[5] for x in meta_vids])
DS = np.concatenate([x[6] for x in meta_vids])
AL = np.concatenate([x[7] for x in meta_vids])
M_sc = 0.5 * (R2 + R5)

sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))
w_v = 0.45 * sig((r_onl_all - 0.78) / 0.03)
VRAM = (1.0 - w_v) * M_sc + w_v * VL

def m_frame(y, s):
    a = roc_auc_score(y, s) * 100
    ap = average_precision_score(y, s) * 100
    fpr, tpr, _ = roc_curve(y, s)
    eer = fpr[np.nanargmin(np.abs((1 - tpr) - fpr))] * 100
    return a, ap, eer

print(f"\n=== [A] UIT-ADRONE UNIFIED MODEL MATRIX (ALL {len(Y):,} FRAMES, mean_r={r_onl_all.mean():.3f}, mean_wV={w_v.mean():.3f}) ===")
for name, sv in [
    ("MemMS (M)",                  M_sc),
    ("DS-VCPM (0.75M+0.25V)",      DS),
    ("VRAM-Gate (tau=0.78)",       VRAM),
    ("Student2x2 (S)",             stu_m_all),
    ("DS + 50% Student",           0.5*DS + 0.5*stu_m_all),
    ("VRAM-Gate + 30% Student",    0.7*VRAM + 0.3*stu_m_all),
    ("VRAM-Gate + 50% Student",    0.5*VRAM + 0.5*stu_m_all),
]:
    a, ap, eer = m_frame(Y, sv)
    print(f"  {name:26s} | AUROC={a:6.2f}% | AP={ap:6.2f}% | EER={eer:5.1f}%")

# 4) True 6-FPS Real-Time Early Alerting on ALL 629 Raw Events + 20-Trial Random Baseline
ev_raw = []
vid_slices = []
off = 0
for vi, (_, fs, y, *_) in enumerate(meta_vids):
    n = len(y); vid_slices.append((off, off + n)); off += n
    in_e, st = False, 0
    for t, yv in enumerate(y):
        if yv == 1 and not in_e: in_e, st = True, t
        elif yv == 0 and in_e: in_e = False; ev_raw.append((vi, st, t - 1))
    if in_e: ev_raw.append((vi, st, n - 1))

def cjump(s, beta=0.05, gamma=1.0, clip_hi=2.0):
    out = np.zeros_like(s, dtype=np.float32); mu = 0.0
    for t in range(len(s)):
        out[t] = s[t] - gamma * mu
        mu = (1.0 - beta) * mu + beta * min(float(s[t]), mu + clip_hi)
    return out

norm_f = int((Y == 0).sum())
norm_h = norm_f / eff_fps / 3600.0
rng = np.random.default_rng(42)

for budget in (5.0, 10.0, 20.0):
    print(f"\n=== [B] UIT-ADRONE TRUE {eff_fps:.1f}-FPS EARLY ALERTING <= {budget:.1f} FA/1k ({len(ev_raw)} Raw Events, Norm={norm_f:,}f={norm_h:.2f}h) ===")
    print(f"  {'Method':22s} | {'FA/1k':>5s} | {'FA/h':>6s} | {'R@1s':>10s} | {'R@2s':>10s} | {'R@3s':>10s} | {'R@5s':>10s} | {'Det':>7s} | {'MedD':>5s}")
    print("  " + "-" * 105)
    # 20-trial random alarm baseline at exact p = budget/1000
    p_rnd = budget / 1000.0
    rr1, rr2, rr3, rr5, rdet = [], [], [], [], []
    for _ in range(20):
        al_rnd = (rng.random(len(Y)) < p_rnd)
        c1=c2=c3=c5=cd=0
        for vi, a, b in ev_raw:
            s0, s1 = vid_slices[vi]; av = al_rnd[s0:s1]
            if a > 0 and av[a - 1]: continue
            hit = next((t for t in range(a, b + 1) if av[t]), None)
            if hit is not None:
                sec = (hit - a) / eff_fps; cd += 1
                if sec <= 1.0+1e-6: c1 += 1
                if sec <= 2.0+1e-6: c2 += 1
                if sec <= 3.0+1e-6: c3 += 1
                if sec <= 5.0+1e-6: c5 += 1
        rr1.append(c1); rr2.append(c2); rr3.append(c3); rr5.append(c5); rdet.append(cd)
    nE = len(ev_raw)
    print(f"  {'Random Baseline (20x)':22s} | {budget:5.2f} | {budget*eff_fps*3.6:6.1f} | {np.mean(rr1):4.1f}({np.mean(rr1)/nE*100:3.1f}%) | {np.mean(rr2):4.1f}({np.mean(rr2)/nE*100:3.1f}%) | {np.mean(rr3):4.1f}({np.mean(rr3)/nE*100:3.1f}%) | {np.mean(rr5):4.1f}({np.mean(rr5)/nE*100:3.1f}%) | {np.mean(rdet):4.1f}/{nE} |   —")

    for name, vec, use_j in [
        ("VRAM-Gate (Raw)",       VRAM, False),
        ("DS_Q25 + Jump",         AL, True),
        ("VRAM+30%S (Q25+Jump)",  0.7*AL + 0.3*stu_q_all, True),
        ("Student2x2 (Q25+Jump)", stu_q_all, True),
    ]:
        sl = [cjump(vec[s0:s1]) if use_j else vec[s0:s1] for s0, s1 in vid_slices]
        sn = np.concatenate([s[meta_vids[vi][2] == 0] for vi, s in enumerate(sl)])
        max_fa = int(np.floor(budget * len(sn) / 1000.0))
        thr = float(np.sort(sn)[::-1][max(0, max_fa - 1)]) + 1e-7
        act_fa = int((sn >= thr).sum())
        c1=c2=c3=c5=cd=0; dl = []
        for vi, a, b in ev_raw:
            av = (sl[vi] >= thr)
            if a > 0 and av[a - 1]: continue
            hit = next((t for t in range(a, b + 1) if av[t]), None)
            if hit is not None:
                sec = (hit - a) / eff_fps; cd += 1; dl.append(sec)
                if sec <= 1.0+1e-6: c1 += 1
                if sec <= 2.0+1e-6: c2 += 1
                if sec <= 3.0+1e-6: c3 += 1
                if sec <= 5.0+1e-6: c5 += 1
        med = float(np.median(dl)) if dl else float("nan")
        print(f"  {name:22s} | {act_fa/len(sn)*1000:5.2f} | {act_fa/norm_h:6.1f} | {c1:3d}({c1/nE*100:4.1f}%) | {c2:3d}({c2/nE*100:4.1f}%) | {c3:3d}({c3/nE*100:4.1f}%) | {c5:3d}({c5/nE*100:4.1f}%) | {cd:3d}/{nE} | {med:4.2f}s")

np.savez_compressed("outputs_paper_final/audit/uit_adrone_vram_full_stride1.npz", r_onl=r_onl_all, stu_m=stu_m_all, stu_q=stu_q_all, y=Y)
print(f"\nDONE in {(time.monotonic()-t0)/60:.1f} min!")
