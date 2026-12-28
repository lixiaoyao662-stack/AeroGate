import os, glob, re, time
import cv2, numpy as np, torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

DATA_ROOT = "/root/autodl-tmp/uav_work/uav-paper1-early-vad/data/Drone-Anomaly/Drone-Anomaly"
nat_key = lambda s: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dino = torch.hub.load(glob.glob(os.path.join(torch.hub.get_dir(), "*dinov2*"))[0], "dinov2_vits14", source="local").eval().to(device)
tf224 = T.Compose([T.Resize((224,224)), T.ToTensor(), T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])

@torch.inference_mode()
def encode_224(paths, bs=64):
    cs, ps = [], []
    for i in range(0, len(paths), bs):
        xs = [tf224(Image.fromarray(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))) for p in paths[i:i+bs]]
        d = dino.forward_features(torch.stack(xs).to(device))
        cs.append(F.normalize(d["x_norm_clstoken"], dim=-1).half())
        ps.append(F.normalize(d["x_norm_patchtokens"], dim=-1).half())
    return torch.cat(cs, 0), torch.cat(ps, 0)

@torch.inference_mode()
def build_vc_nb(tr_pt_h, rad=1):
    M = tr_pt_h.shape[0]; ksize = 2 * rad + 1
    x = tr_pt_h.view(M, 16, 16, 384).permute(0, 3, 1, 2)
    x = F.pad(x, (rad, rad, rad, rad), mode="replicate")
    return x.unfold(2, ksize, 1).unfold(3, ksize, 1).permute(0, 2, 3, 4, 5, 1).reshape(M, 256, ksize*ksize, 384).contiguous()

@torch.inference_mode()
def compute_r_onl_vid(paths, tr_c, tr_p, tr_nb, kv=16):
    N = len(paths)
    r_onl = np.zeros(N, np.float32)
    for st in range(0, N, 64):
        bp = paths[st:st+64]
        te_c, te_p = encode_224(bp, bs=64)
        sim_v = torch.matmul(te_c, tr_c.T).float()
        top_idx = torch.topk(sim_v, k=min(kv, len(tr_c)), dim=-1).indices
        for i in range(len(bp)):
            qi = te_p[i]; qb = qi.view(256, 1, 384); idx = top_idx[i]
            dB = 1.0 - torch.matmul(qi, tr_p[idx].reshape(-1, 384).T).max(dim=-1).values.float()
            dD = 1.0 - torch.bmm(qb, tr_nb[idx].permute(1, 0, 2, 3).reshape(256, -1, 384).transpose(1, 2)).squeeze(1).max(dim=-1).values.float()
            r_onl[st + i] = float(torch.median(dB) / (torch.median(dD) + 1e-6))
    return r_onl

t0 = time.monotonic()
aud = np.load("outputs_paper_final/audit/drone_all_branches_stride1.npz", allow_pickle=False)
sc_arr, vid_arr, y_arr = aud["scene"], aud["video"], aud["y"].astype(int)
m_arr, v_arr = aud["m"], aud["v"]
mq_arr = 0.5 * (aud["zq2"] + aud["zq5"])
scenes = sorted([d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d))])

r_all = np.zeros(len(y_arr), dtype=np.float32)
for sc in scenes:
    sc_dir = os.path.join(DATA_ROOT, sc)
    tr_dirs, te_dirs = [], []
    for r, _, fs in os.walk(sc_dir):
        if any(f.lower().endswith((".jpg",".png",".jpeg")) for f in fs):
            par = os.path.basename(os.path.dirname(r))
            if par == "train": tr_dirs.append(r)
            elif par == "test": te_dirs.append(r)
    tr_dirs.sort(key=nat_key); te_dirs.sort(key=nat_key)
    tr_paths = []
    for td in tr_dirs:
        imgs = sorted([f for f in os.listdir(td) if f.lower().endswith((".jpg",".png",".jpeg"))], key=nat_key)
        tr_paths.extend([os.path.join(td, imgs[k]) for k in range(0, len(imgs), 24)])
    if len(tr_paths) > 360:
        tr_paths = tr_paths[::max(1, len(tr_paths)//360)][:360]
    tr_c, tr_p = encode_224(tr_paths)
    tr_nb = build_vc_nb(tr_p, rad=1)

    for td in te_dirs:
        rel = os.path.relpath(td, sc_dir).replace(os.sep, "_")
        mask_v = (sc_arr == sc) & (vid_arr == rel)
        imgs = sorted([f for f in os.listdir(td) if f.lower().endswith((".jpg",".png",".jpeg"))], key=nat_key)
        r_all[mask_v] = compute_r_onl_vid([os.path.join(td, f) for f in imgs[:int(mask_v.sum())]], tr_c, tr_p, tr_nb)
    print(f"  Computed r_onl for {sc:24s} | mean_r={r_all[sc_arr==sc].mean():.3f} ({time.monotonic()-t0:.1f}s)", flush=True)

np.savez_compressed("outputs_paper_final/audit/drone_vram_r_onl_stride1.npz", r_onl=r_all)

def sig(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))
def eer_fn(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    return float(fpr[np.nanargmin(np.abs((1 - tpr) - fpr))] * 100)

# 1) 100% ALL-FRAME 35,843-frame table
w_78 = 0.45 * sig((r_all - 0.78) / 0.03)
w_80 = 0.45 * sig((r_all - 0.80) / 0.03)

for label, w in [("Fixed DS (0.25)", np.full_like(r_all, 0.25)),
                 ("Fixed V33 (0.333)", np.full_like(r_all, 1/3)),
                 ("VRAM_Gate (t=.78,T=.03,m=.45)", w_78),
                 ("VRAM_Gate (t=.80,T=.03,m=.45)", w_80)]:
    S = (1.0 - w) * m_arr + w * v_arr
    aucs, aps, eers = [], [], []
    print(f"\n=== {label} (100% ALL 35,843 FRAMES, STRICT CAUSAL) ===")
    print(f"  {'Scene':24s} | {'AUROC':>7s} | {'AP':>7s} | {'EER':>6s} | {'mean_wV':>7s}")
    print("  " + "-" * 62)
    for sc in scenes:
        h = (sc_arr == sc)
        a = roc_auc_score(y_arr[h], S[h]) * 100
        ap = average_precision_score(y_arr[h], S[h]) * 100
        er = eer_fn(y_arr[h], S[h])
        aucs.append(a); aps.append(ap); eers.append(er)
        print(f"  {sc:24s} | {a:6.2f}% | {ap:6.2f}% | {er:5.1f}% | {w[h].mean():7.3f}")
    print("  " + "-" * 62)
    print(f"  {'MACRO-7 MEAN':24s} | {np.mean(aucs):6.2f}% | {np.mean(aps):6.2f}% | {np.mean(eers):5.1f}%")

# 2) Vehicle Roundabout per-video sanity audit
print("\n=== SANITY AUDIT: VEHICLE ROUNDABOUT PER-VIDEO (t=.80) ===")
S80 = (1.0 - w_80) * m_arr + w_80 * v_arr
for vd in np.unique(vid_arr[sc_arr == "Vehicle Roundabout"]):
    h = (sc_arr == "Vehicle Roundabout") & (vid_arr == vd)
    a_m = roc_auc_score(y_arr[h], m_arr[h])*100
    a_v = roc_auc_score(y_arr[h], v_arr[h])*100
    a_g = roc_auc_score(y_arr[h], S80[h])*100
    print(f"  {vd:20s} | N={h.sum():4d} pos={y_arr[h].sum():3d} | M={a_m:5.2f}% V={a_v:5.2f}% Gate={a_g:5.2f}% | r_norm={r_all[h&(y_arr==0)].mean():.3f} r_abn={r_all[h&(y_arr==1)].mean():.3f}")

# 3) Strictly <= budget Early Alerting (Stride=16 clock, 26 events)
vids, seen = [], set()
for sc, vd in zip(sc_arr, vid_arr):
    k = (str(sc), str(vd))
    if k not in seen:
        seen.add(k); vids.append((str(sc), str(vd), np.flatnonzero((sc_arr == sc) & (vid_arr == vd))))
events, nm16 = [], []
for vi, (sc, vd, idx) in enumerate(vids):
    y16 = y_arr[idx][::16]; nm16.append(y16 == 0)
    in_e, st = False, 0
    for t, yv in enumerate(y16):
        if yv == 1 and not in_e: in_e, st = True, t
        elif yv == 0 and in_e: in_e = False; events.append((len(events), sc, vd, vi, st, t - 1))
    if in_e: events.append((len(events), sc, vd, vi, st, len(y16) - 1))

def cjump(s16, beta=0.05, gamma=1.0, clip_hi=2.0):
    out = np.zeros_like(s16, dtype=np.float32); mu = 0.0
    for t in range(len(s16)):
        out[t] = s16[t] - gamma * mu
        mu = (1.0 - beta) * mu + beta * min(float(s16[t]), mu + clip_hi)
    return out

q_g80 = (1.0 - w_80) * mq_arr + w_80 * v_arr
q_v33 = (2.0 * mq_arr + v_arr) / 3.0
for budget in (5.0, 10.0, 20.0):
    print(f"\n=== EARLY ALERTING <= {budget:.1f} FA/1k (Stride=16, 26 Events, Strictly <= Budget) ===")
    for name, vec, use_j in [
        ("V33_Q25",              q_v33, False),
        ("V33_Q25 + Jump",       q_v33, True),
        ("VRAM_Gate80_Q25",      q_g80, False),
        ("VRAM_Gate80_Q25+Jump", q_g80, True),
    ]:
        s16_l = [cjump(vec[idx][::16]) if use_j else vec[idx][::16] for _, _, idx in vids]
        sn = np.concatenate([s[nm] for s, nm in zip(s16_l, nm16)])
        max_fa = int(np.floor(budget * len(sn) / 1000.0))
        thr = float(np.sort(sn)[::-1][max(0, max_fa - 1)]) + 1e-7
        act_fa = int((sn >= thr).sum())
        t05 = w1s = det = 0; dl = []
        for eid, sc, vd, vi, a, b in events:
            al = (s16_l[vi] >= thr)
            if a > 0 and al[a - 1]: continue
            hit = next((t for t in range(a, b + 1) if al[t]), None)
            if hit is not None:
                d = hit - a; det += 1; dl.append(d * 16.0 / 30.0)
                if d <= 5: t05 += 1
                if d <= 1: w1s += 1
        print(f"  {name:22s} | FA={act_fa/len(sn)*1000:5.2f} | T0-5={t05:2d}/26({t05/26*100:4.1f}%) | <=1s={w1s:2d}/26 | Det={det:2d}/26 | MeanD={np.mean(dl):4.2f}s | MedD={np.median(dl):4.2f}s")

print(f"\nTOTAL WALL TIME: {(time.monotonic()-t0)/60:.1f} min")
