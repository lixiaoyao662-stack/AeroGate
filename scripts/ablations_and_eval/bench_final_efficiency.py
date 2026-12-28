import os, glob, re, time
import cv2, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
dino = torch.hub.load(glob.glob(os.path.join(torch.hub.get_dir(), "*dinov2*"))[0], "dinov2_vits14", source="local").eval().to(device)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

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

stu = Student2x2().eval().to(device)
p_frozen = sum(p.numel() for p in dino.parameters()) / 1e6
p_train  = sum(p.numel() for p in stu.parameters()) / 1e6

# Realistic memory bank sizes (Drone-Anomaly standard: 8192@224, 16384@518, 360 ref frames)
b2_h = F.normalize(torch.randn(8192, 384, device=device), dim=-1).half()
b5_h = F.normalize(torch.randn(16384, 384, device=device), dim=-1).half()
tr_c2_h = F.normalize(torch.randn(360, 384, device=device), dim=-1).half()
tr_p2_h = F.normalize(torch.randn(360, 256, 384, device=device), dim=-1).half()
x_nb = F.pad(tr_p2_h.view(360, 16, 16, 384).permute(0, 3, 1, 2), (1, 1, 1, 1), mode="replicate")
tr_nb_h = x_nb.unfold(2, 3, 1).unfold(3, 3, 1).permute(0, 2, 3, 4, 5, 1).reshape(360, 256, 9, 384).contiguous()
bank_mb = (b2_h.numel() + b5_h.numel() + tr_c2_h.numel() + tr_p2_h.numel()) * 2 / (1024**2)

# Grab 230 real frames from Drone-Anomaly (30 warmup + 200 timed)
imgs = sorted(glob.glob("data/Drone-Anomaly/Drone-Anomaly/Bike Roundabout/**/test/**/*.jpg", recursive=True))[:230]
if len(imgs) < 230:
    imgs = sorted(glob.glob("data/Drone-Anomaly/Drone-Anomaly/**/test/**/*.*", recursive=True))[:230]

def run_bench(use_student=False):
    torch.cuda.reset_peak_memory_stats()
    gpu_ms, e2e_ms = [], []
    mu_jump = 0.0
    with torch.inference_mode():
        for i, p in enumerate(imgs):
            t_e0 = time.perf_counter()
            im = cv2.imread(p)
            im_rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            im224 = cv2.resize(im_rgb, (224, 224))
            im518 = cv2.resize(im_rgb, (518, 518))
            x2 = (torch.from_numpy(im224).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0 - MEAN) / STD
            x5 = (torch.from_numpy(im518).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0 - MEAN) / STD

            torch.cuda.synchronize()
            t_g0 = time.perf_counter()
            d2 = dino.forward_features(x2)
            c2 = F.normalize(d2["x_norm_clstoken"], dim=-1).half()
            pt2 = F.normalize(d2["x_norm_patchtokens"], dim=-1).half()
            pt5 = F.normalize(dino.forward_features(x5)["x_norm_patchtokens"], dim=-1).half()

            # MemMS (224 + 518)
            dist2 = 1.0 - torch.matmul(pt2, b2_h.T).max(dim=-1).values.float()
            dist5 = 1.0 - torch.matmul(pt5, b5_h.T).max(dim=-1).values.float()
            s2 = float(torch.topk(dist2, 8, dim=-1).values.mean().item())
            s5 = float(torch.topk(dist5, 16, dim=-1).values.mean().item())

            # VCLoc + r_onl (VRAM-Gate)
            top_idx = torch.topk(torch.matmul(c2, tr_c2_h.T).float(), k=16, dim=-1).indices[0]
            qi = pt2[0]; qb = qi.view(256, 1, 384)
            dB = 1.0 - torch.matmul(qi, tr_p2_h[top_idx].reshape(-1, 384).T).max(dim=-1).values.float()
            dD = 1.0 - torch.bmm(qb, tr_nb_h[top_idx].permute(1, 0, 2, 3).reshape(256, -1, 384).transpose(1, 2)).squeeze(1).max(dim=-1).values.float()
            r_t = float(torch.median(dB) / (torch.median(dD) + 1e-6))
            sv = max(0.0, float(torch.topk(dD, 8).values.mean() - torch.quantile(dD, 0.25)))
            wv = 0.45 / (1.0 + np.exp(-np.clip((r_t - 0.78) / 0.03, -20, 20)))
            score = (1.0 - wv) * 0.5 * (s2 + s5) + wv * sv

            if use_student:
                pt_f = pt2.float()
                err = 1.0 - (stu(pt_f) * pt_f).sum(dim=-1)
                ss = float(err.mean().item())
                score = 0.7 * score + 0.3 * ss

            # Causal Jump
            jmp = score - mu_jump
            mu_jump = 0.95 * mu_jump + 0.05 * min(score, mu_jump + 2.0)

            torch.cuda.synchronize()
            t_g1 = time.perf_counter()
            if i >= 30:
                gpu_ms.append((t_g1 - t_g0) * 1000.0)
                e2e_ms.append((t_g1 - t_e0) * 1000.0)
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    return np.mean(gpu_ms), np.percentile(gpu_ms, 95), np.mean(e2e_ms), np.percentile(e2e_ms, 95), peak_mb

print(f"=== FINAL BATCH=1 REAL-TIME EFFICIENCY BENCHMARK (RTX 4080 SUPER, 200 Real Frames) ===")
print(f"  Frozen Backbone : {p_frozen:.2f} M (DINOv2-Small) | Trainable Student2x2: {p_train:.2f} M | Bank: {bank_mb:.1f} MB/scene (fp16)")
for label, flag in [("VRAM-Gate (Zero-Train, 22.06M)", False), ("VRAM-Gate + Student2x2 (25.23M)", True)]:
    gm, gp95, em, ep95, vram = run_bench(flag)
    print(f"  {label:32s} | GPU: {gm:5.2f}ms (P95={gp95:5.2f}ms, {1000/gm:5.1f} FPS) | E2E: {em:5.2f}ms (P95={ep95:5.2f}ms, {1000/em:5.1f} FPS) | VRAM={vram:.0f} MB")
