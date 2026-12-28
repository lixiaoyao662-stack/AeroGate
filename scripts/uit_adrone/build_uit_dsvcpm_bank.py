import os, glob, re, time
import cv2, numpy as np, torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

TRAIN_ROOT = "/root/autodl-tmp/uav_work/UIT-ADrone/train/frames"
OUT_BANK   = "outputs_paper_final/uit_adrone_dsvcpm_bank.pt"
os.makedirs("outputs_paper_final", exist_ok=True)
nat_key = lambda s: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert device.type == "cuda", "请切回 GPU 有卡模式再运行！"

dino = torch.hub.load(glob.glob(os.path.join(torch.hub.get_dir(), "*dinov2*"))[0], "dinov2_vits14", source="local").eval().to(device)
tf224 = T.Compose([T.Resize((224,224)), T.ToTensor(), T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])
tf518 = T.Compose([T.Resize((518,518)), T.ToTensor(), T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])

vid_dirs = sorted([os.path.join(TRAIN_ROOT, d) for d in os.listdir(TRAIN_ROOT) if os.path.isdir(os.path.join(TRAIN_ROOT, d))], key=nat_key)
tr_paths = []
tot_tr_frames = 0
for vd in vid_dirs:
    imgs = sorted([f for f in os.listdir(vd) if f.lower().endswith((".jpg",".png",".jpeg"))], key=nat_key)
    tot_tr_frames += len(imgs)
    if not imgs: continue
    idxs = np.linspace(0, len(imgs) - 1, min(24, len(imgs)), dtype=int)
    for k in idxs:
        tr_paths.append(os.path.join(vd, imgs[k]))

print(f"[1/3] Found {len(vid_dirs)} train videos ({tot_tr_frames} total frames) -> sampled {len(tr_paths)} diverse frames.", flush=True)
t0 = time.monotonic()

@torch.inference_mode()
def enc_paths(paths, tf_fn, bs=32, need_cls=False):
    cs, ps = [], []
    for i in range(0, len(paths), bs):
        xs = [tf_fn(Image.fromarray(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))) for p in paths[i:i+bs]]
        d = dino.forward_features(torch.stack(xs, 0).to(device))
        ps.append(F.normalize(d["x_norm_patchtokens"], dim=-1).half().cpu())
        if need_cls:
            cs.append(F.normalize(d["x_norm_clstoken"], dim=-1).half().cpu())
    return (torch.cat(cs, 0), torch.cat(ps, 0)) if need_cls else torch.cat(ps, 0)

tr_c2, tr_p2 = enc_paths(tr_paths, tf224, bs=64, need_cls=True)
tr_p5 = enc_paths(tr_paths, tf518, bs=16, need_cls=False)
print(f"[2/3] Encoded 224 & 518 train patches in {time.monotonic()-t0:.1f}s.", flush=True)

rng = np.random.default_rng(42)
f2 = tr_p2.reshape(-1, 384)
f5 = tr_p5.reshape(-1, 384)
b2_h = f2[rng.choice(len(f2), min(16384, len(f2)), replace=False)].contiguous()
b5_h = f5[rng.choice(len(f5), min(32768, len(f5)), replace=False)].contiguous()

@torch.inference_mode()
def score_global_batch(pt_gpu, bank_gpu, topk):
    rr, qq = [], []
    for i in range(0, len(pt_gpu), 16):
        q = pt_gpu[i:i+16].to(device)
        sim = torch.matmul(q, bank_gpu.T)
        dist = 1.0 - sim.max(dim=-1).values.float()
        tm = torch.topk(dist, k=topk, dim=-1).values.mean(dim=-1)
        q25 = torch.quantile(dist, 0.25, dim=-1)
        rr.append(tm.cpu().numpy()); qq.append((tm - q25).clamp(min=0.0).cpu().numpy())
    return np.concatenate(rr), np.concatenate(qq)

def tr_gstats(tr_pt, topk, cap):
    be = tr_pt[0::2].reshape(-1, 384); bo = tr_pt[1::2].reshape(-1, 384)
    be = be[rng.choice(len(be), min(cap, len(be)), replace=False)].to(device)
    bo = bo[rng.choice(len(bo), min(cap, len(bo)), replace=False)].to(device)
    r1, c1 = score_global_batch(tr_pt[0::2], bo, topk)
    r2, c2 = score_global_batch(tr_pt[1::2], be, topk)
    rr, cc = np.concatenate([r1, r2]), np.concatenate([c1, c2])
    return rr, cc, float(rr.mean()), float(max(rr.std(), 1e-4)), float(cc.mean()), float(max(cc.std(), 1e-4))

_, tr_q2, mu_r2, sd_r2, mu_q2, sd_q2 = tr_gstats(tr_p2, 8, 8192)
_, tr_q5, mu_r5, sd_r5, mu_q5, sd_q5 = tr_gstats(tr_p5, 16, 16384)

@torch.inference_mode()
def tr_vcloc_loo(tr_c, tr_p, kv=16, topk=8):
    M = len(tr_c)
    tc_g = tr_c.to(device)
    x = tr_p.to(device).view(M, 16, 16, 384).permute(0, 3, 1, 2)
    x = F.pad(x, (1, 1, 1, 1), mode="replicate")
    tr_nb = x.unfold(2, 3, 1).unfold(3, 3, 1).permute(0, 2, 3, 4, 5, 1).reshape(M, 256, 9, 384).contiguous()
    sim_v = torch.matmul(tc_g, tc_g.T).float()
    sim_v.fill_diagonal_(-2.0)
    top_v = torch.topk(sim_v, k=min(kv, M-1), dim=-1).indices
    con = np.zeros(M, dtype=np.float32)
    for i in range(M):
        nb = tr_nb[top_v[i]].permute(1, 0, 2, 3).reshape(256, -1, 384)
        q  = tr_p[i].to(device).view(256, 1, 384)
        dist = 1.0 - torch.bmm(q, nb.transpose(1, 2)).squeeze(1).max(dim=-1).values.float()
        tm = float(torch.topk(dist, k=topk).values.mean().item())
        con[i] = max(0.0, tm - float(torch.quantile(dist, 0.25).item()))
    return con

tr_vl = tr_vcloc_loo(tr_c2, tr_p2, kv=16, topk=8)
mu_vl, sd_vl = float(tr_vl.mean()), float(max(tr_vl.std(), 1e-4))
n_m = min(len(tr_q2), len(tr_q5), len(tr_vl))
tr_al = 0.4*((tr_q2[:n_m]-mu_q2)/sd_q2) + 0.4*((tr_q5[:n_m]-mu_q5)/sd_q5) + 0.2*((tr_vl[:n_m]-mu_vl)/sd_vl)
thr_al = float(np.quantile(tr_al, 0.995))

payload = {
    "b2_h": b2_h, "b5_h": b5_h, "tr_c2_h": tr_c2, "tr_p2_h": tr_p2,
    "stats": {
        "mu_r2": mu_r2, "sd_r2": sd_r2, "mu_q2": mu_q2, "sd_q2": sd_q2,
        "mu_r5": mu_r5, "sd_r5": sd_r5, "mu_q5": mu_q5, "sd_q5": sd_q5,
        "mu_vl": mu_vl, "sd_vl": sd_vl, "thr_al": thr_al
    },
    "n_train_videos": len(vid_dirs), "n_train_sampled": len(tr_paths)
}
torch.save(payload, OUT_BANK)
sz_mb = os.path.getsize(OUT_BANK) / (1024**2)
print(f"[3/3] DONE in {time.monotonic()-t0:.1f}s! Saved DS-VCPM bank -> {OUT_BANK} ({sz_mb:.1f} MB)")
