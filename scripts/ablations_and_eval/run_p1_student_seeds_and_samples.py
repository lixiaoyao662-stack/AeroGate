import os, re, glob, time
import cv2, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
t0 = time.monotonic()
nat_key = lambda p: [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', os.path.basename(p))]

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

# 1) Cache UIT-ADrone stride=8 test patch features once (~45s with 8 workers)
test_root = "/root/autodl-tmp/uav_work/UIT-ADrone/test/frames"
cache_files = sorted(glob.glob("outputs_paper_final/uit_adrone_cache/*.npz"))
paths, ys, vrams = [], [], []
vram_npz = np.load("outputs_paper_final/audit/uit_adrone_vram_full_stride1.npz", allow_pickle=False)
r_onl_all = vram_npz["r_onl"]
sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

off = 0
for cf in cache_files:
    vname = os.path.splitext(os.path.basename(cf))[0]
    d = np.load(cf)
    fs = sorted(glob.glob(os.path.join(test_root, vname, "*.jpg")) + glob.glob(os.path.join(test_root, vname, "*.png")), key=nat_key)
    n = min(len(fs), len(d["y"]), len(d["ds"]))
    r_v = r_onl_all[off:off+n]; off += n
    w_v = 0.45 * sig((r_v - 0.78) / 0.03)
    vram_v = (1.0 - w_v) * 0.5 * (d["r2"][:n] + d["r5"][:n]) + w_v * d["vl"][:n]
    idx = np.arange(0, n, 8)
    paths.extend([fs[j] for j in idx])
    ys.append(d["y"][:n][idx].astype(int))
    vrams.append(vram_v[idx].astype(np.float32))

Y = np.concatenate(ys); VRAM = np.concatenate(vrams)

class ImgDS(Dataset):
    def __init__(self, ps): self.ps = ps
    def __len__(self): return len(self.ps)
    def __getitem__(self, i):
        im = cv2.cvtColor(cv2.resize(cv2.imread(self.ps[i]), (224, 224)), cv2.COLOR_BGR2RGB)
        return torch.from_numpy(im).permute(2, 0, 1)

dl = DataLoader(ImgDS(paths), batch_size=128, shuffle=False, num_workers=8, pin_memory=True)
dino = torch.hub.load(glob.glob(os.path.join(torch.hub.get_dir(), "*dinov2*"))[0], "dinov2_vits14", source="local").eval().to(device)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

te_p_l = []
with torch.inference_mode():
    for xb in dl:
        x = (xb.to(device, non_blocking=True).float() / 255.0 - MEAN) / STD
        with torch.amp.autocast('cuda'):
            pt = F.normalize(dino.forward_features(x)["x_norm_patchtokens"], dim=-1).half().cpu()
        te_p_l.append(pt)
te_p = torch.cat(te_p_l, 0)
print(f"[1/2] Cached {len(te_p):,} stride=8 test frames in {time.monotonic()-t0:.1f}s", flush=True)

bank = torch.load("outputs_paper_final/uit_adrone_dsvcpm_bank.pt", map_location="cpu", weights_only=False)
tr_p2_full = bank["tr_p2_h"].float()  # [984, 256, 384]

def train_and_eval(tr_sub, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    stu = Student2x2().to(device)
    x_tr = tr_sub.to(device)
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
    with torch.inference_mode():
        tr_e = []
        for i in range(0, len(x_tr), 128):
            xb = x_tr[i:i+128]
            tr_e.append((1.0 - (stu(xb) * xb).sum(dim=-1)).mean(dim=-1).cpu().numpy())
        tr_e = np.concatenate(tr_e)
        mu, sd = float(tr_e.mean()), float(max(tr_e.std(), 1e-4))
        te_e = []
        for i in range(0, len(te_p), 256):
            xb = te_p[i:i+256].float().to(device)
            te_e.append((1.0 - (stu(xb) * xb).sum(dim=-1)).mean(dim=-1).cpu().numpy())
        te_z = (np.concatenate(te_e) - mu) / sd
    a_s = roc_auc_score(Y, te_z) * 100
    a_g30 = roc_auc_score(Y, 0.7 * VRAM + 0.3 * te_z) * 100
    return a_s, a_g30

print("\n=== [A] 3-SEED STABILITY (N_train = 984 normal frames, UIT-ADrone stride=8) ===")
s_l, g_l = [], []
for sd in (42, 123, 2026):
    a_s, a_g = train_and_eval(tr_p2_full, sd)
    s_l.append(a_s); g_l.append(a_g)
    print(f"  Seed={sd:4d} | Student2x2={a_s:6.2f}% | VRAM-Gate-S30={a_g:6.2f}%", flush=True)
print(f"  MEAN±STD  | Student2x2={np.mean(s_l):.2f}% ± {np.std(s_l):.2f}% | VRAM-Gate-S30={np.mean(g_l):.2f}% ± {np.std(g_l):.2f}%")

print("\n=== [B] NORMAL TRAINING SAMPLE EFFICIENCY (Seed=42, UIT-ADrone stride=8) ===")
for n_sub in (246, 492, 984):
    step = max(1, len(tr_p2_full) // n_sub)
    sub = tr_p2_full[::step][:n_sub]
    a_s, a_g = train_and_eval(sub, 42)
    print(f"  N_train={len(sub):3d} ({len(sub)/59186*100:.2f}% of train) | Student2x2={a_s:6.2f}% | VRAM-Gate-S30={a_g:6.2f}%", flush=True)
print(f"\nDONE in {time.monotonic()-t0:.1f}s!")
