import os, glob, re, time, json
import cv2, numpy as np, torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score

DATA_ROOT = "/root/autodl-tmp/uav_work/uav-paper1-early-vad/data/Drone-Anomaly/Drone-Anomaly"
nat_key = lambda s: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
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
def score_pair_top16(te_c, te_p, tr_c, tr_p, tr_nb, kv=16, topk=8, leave_self=False):
    N, M = te_c.shape[0], tr_c.shape[0]
    kv_eff = min(kv, M - (1 if leave_self else 0))
    sim_v = torch.matmul(te_c, tr_c.T).float()
    if leave_self:
        sim_v.fill_diagonal_(-2.0)
    top_idx = torch.topk(sim_v, k=kv_eff, dim=-1).indices
    sA = np.zeros(N, np.float32)
    sB = np.zeros(N, np.float32)
    r_onl = np.zeros(N, np.float32)
    for i in range(N):
        qi = te_p[i]; qb = qi.view(256, 1, 384); idx = top_idx[i]
        dA = 1.0 - torch.matmul(qi, tr_p[idx].reshape(-1, 384).T).max(dim=-1).values.float()
        dB = 1.0 - torch.bmm(qb, tr_nb[idx].permute(1, 0, 2, 3).reshape(256, -1, 384).transpose(1, 2)).squeeze(1).max(dim=-1).values.float()
        sA[i] = max(0.0, float((torch.topk(dA, topk).values.mean() - torch.quantile(dA, 0.25)).item()))
        sB[i] = max(0.0, float((torch.topk(dB, topk).values.mean() - torch.quantile(dB, 0.25)).item()))
        r_onl[i] = float(torch.median(dA) / (torch.median(dB) + 1e-6))
    return sA, sB, r_onl

sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))
scenes = sorted([d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d))])
t0 = time.monotonic()

print(f"=== P1 PURE SPATIAL-CONSTRAINT ISOLATION (SAME 224px, SAME Top-16 VIEWS, ALL 35,843 FRAMES) ===")
print(f"{'Scene':24s} | {'A:Unrest':>8s} | {'B:Loc3x3':>8s} | {'C1:Fix25':>8s} | {'C2:Fix45':>8s} | {'D:Gate':>8s} | {'D-C1':>6s}")
print("-" * 88)
res_auc = {k: [] for k in ["A", "B", "C1", "C2", "D"]}
res_ap  = {k: [] for k in ["A", "B", "C1", "C2", "D"]}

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
    tr_A, tr_B, _ = score_pair_top16(tr_c, tr_p, tr_c, tr_p, tr_nb, leave_self=True)
    muA, sdA = float(tr_A.mean()), float(max(tr_A.std(), 1e-4))
    muB, sdB = float(tr_B.mean()), float(max(tr_B.std(), 1e-4))

    ys, lA, lB, lR = [], [], [], []
    for td in te_dirs:
        imgs = sorted([f for f in os.listdir(td) if f.lower().endswith((".jpg",".png",".jpeg"))], key=nat_key)
        gt = np.load(td + ".npy").astype(int)
        paths = [os.path.join(td, f) for f in imgs[:len(gt)]]
        sA_v, sB_v, r_v = np.zeros(len(paths), np.float32), np.zeros(len(paths), np.float32), np.zeros(len(paths), np.float32)
        for i in range(0, len(paths), 64):
            bp = paths[i:i+64]
            tc, tp = encode_224(bp, bs=64)
            a, b, r = score_pair_top16(tc, tp, tr_c, tr_p, tr_nb, leave_self=False)
            k = len(bp)
            sA_v[i:i+k], sB_v[i:i+k], r_v[i:i+k] = a, b, r
        ys.append(gt[:len(paths)])
        lA.append((sA_v - muA) / sdA)
        lB.append((sB_v - muB) / sdB)
        lR.append(r_v)

    Y = np.concatenate(ys)
    zA, zB, R = np.concatenate(lA), np.concatenate(lB), np.concatenate(lR)
    w = 0.45 * sig((R - 0.78) / 0.03)
    scores = {
        "A":  zA,
        "B":  zB,
        "C1": 0.75 * zA + 0.25 * zB,
        "C2": 0.55 * zA + 0.45 * zB,
        "D":  (1.0 - w) * zA + w * zB,
    }
    row = {}
    for k, sv in scores.items():
        row[k] = roc_auc_score(Y, sv) * 100
        res_auc[k].append(row[k])
        res_ap[k].append(average_precision_score(Y, sv) * 100)
    print(f"{sc:24s} | {row['A']:7.2f}% | {row['B']:7.2f}% | {row['C1']:7.2f}% | {row['C2']:7.2f}% | {row['D']:7.2f}% | {row['D']-row['C1']:+5.2f}", flush=True)

print("-" * 88)
print(f"{'MACRO-7 AUROC':24s} | " + " | ".join(f"{np.mean(res_auc[k]):7.2f}%" for k in ["A","B","C1","C2","D"]) + f" | {np.mean(res_auc['D'])-np.mean(res_auc['C1']):+5.2f}")
print(f"{'MACRO-7 AP':24s} | " + " | ".join(f"{np.mean(res_ap[k]):7.2f}%" for k in ["A","B","C1","C2","D"]) + f" | {np.mean(res_ap['D'])-np.mean(res_ap['C1']):+5.2f}")
print(f"Elapsed: {(time.monotonic()-t0)/60:.1f} min")
