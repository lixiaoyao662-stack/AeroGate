import os, glob, re, time, csv, gc
import cv2, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import roc_auc_score

DATA_ROOT = "/root/autodl-tmp/uav_work/uav-paper1-early-vad/data/Drone-Anomaly/Drone-Anomaly"
AUD_PATH  = "outputs_paper_final/audit/drone_all_branches_stride1.npz"
OUT       = "outputs_paper_final/stage2_3_drone_gpu"
CACHE_DIR = os.path.join(OUT, "cache_vitb_oos")
os.makedirs(CACHE_DIR, exist_ok=True)

nat_key = lambda s: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

tf224 = T.Compose([T.Resize((224,224)), T.ToTensor(), T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])
tf518 = T.Compose([T.Resize((518,518)), T.ToTensor(), T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])

class DualImgDS(Dataset):
    def __init__(self, paths): self.paths = paths
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        img = Image.fromarray(cv2.cvtColor(cv2.imread(self.paths[i]), cv2.COLOR_BGR2RGB))
        return tf224(img), tf518(img)

def sig(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

def extract_events(y):
    y = np.asarray(y, dtype=int)
    ev, in_ev, st = [], False, 0
    for i, v in enumerate(y):
        if v == 1 and not in_ev: in_ev, st = True, i
        elif v == 0 and in_ev: ev.append((st, i - 1)); in_ev = False
    if in_ev: ev.append((st, len(y) - 1))
    return ev

def clipped_ema_baseline(x, beta=0.05, delta=2.0):
    mu_prev = np.zeros(len(x), dtype=np.float64)
    mu = 0.0
    for t in range(len(x)):
        mu_prev[t] = mu
        j = float(x[t]) - mu
        mu = mu + beta * min(j, delta)
    return mu_prev

def build_alert_heads(gq_list, sq_list, stride=16, beta=0.05, delta=2.0):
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
    for gq, sq in zip(gq_list, sq_list):
        G = gq[::stride].astype(np.float64)
        S = sq[::stride].astype(np.float64)
        J_G = G - clipped_ema_baseline(G, beta, delta)
        J_S = S - clipped_ema_baseline(S, beta, delta)
        mu_73 = clipped_ema_baseline(0.7 * G + 0.3 * S, beta, delta)
        mu_55 = clipped_ema_baseline(0.5 * G + 0.5 * S, beta, delta)
        for name, a, b, bm, am in specs:
            if name == "Gate-only": sc = J_G
            elif name == "Recon-only": sc = J_S
            else:
                if bm == "shared":
                    mu_U = mu_73 if abs(a - 0.7) < 1e-6 else mu_55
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

def eval_drone_with_thr(d_ys_list, d_raw_events, ss_list, thr):
    fp_dec = sum(int(np.sum((ss > thr) & (ys == 0))) for ys, ss in zip(d_ys_list, ss_list))
    n_norm = sum(int(np.sum(ys == 0)) for ys in d_ys_list)
    fp_ons = sum(count_fp_onsets(ys, (ss > thr).astype(int)) for ys, ss in zip(d_ys_list, ss_list))
    det = t05 = r1 = r5 = new_trig = 0
    delays = []
    ev_dly = np.full(len(d_raw_events), np.nan, dtype=np.float64)
    for ei, (vi, st_f, ed_f) in enumerate(d_raw_events):
        first_step = int(np.ceil(st_f / 16.0))
        last_step  = int(np.floor(ed_f / 16.0))
        if first_step > last_step: continue
        al = (ss_list[vi] > thr)
        prev_al = np.concatenate([[False], al[:-1]])
        if np.any((al & (~prev_al))[first_step:last_step+1]):
            new_trig += 1
        hits = np.where(al[first_step:last_step+1])[0]
        if len(hits) > 0:
            det += 1
            hit_frame = (first_step + int(hits[0])) * 16
            d_sec = max(0.0, (hit_frame - st_f) / 30.0)
            delays.append(d_sec)
            ev_dly[ei] = d_sec
            if int(hits[0]) <= 5: t05 += 1
            if d_sec <= 1.0 + 1e-9: r1 += 1
            if d_sec <= 5.0 + 1e-9: r5 += 1
    medd = float(np.median(delays)) if delays else float("nan")
    return dict(thr=thr, fa1k=1000.0*fp_dec/max(1,n_norm), fp_dec=fp_dec, n_norm=n_norm,
                fp_ons=fp_ons, det=det, new_trig=new_trig, t05=t05, r1=r1, r5=r5, medd=medd), ev_dly

class Student2x2(nn.Module):
    def __init__(self, d=768, h=256):
        super().__init__()
        self.d = d
        self.enc1 = nn.Sequential(nn.Conv2d(d, h, 3, 2, 1), nn.BatchNorm2d(h), nn.GELU())
        self.enc2 = nn.Sequential(nn.Conv2d(h, h, 3, 2, 1), nn.BatchNorm2d(h), nn.GELU())
        self.enc3 = nn.Sequential(nn.Conv2d(h, h, 3, 2, 1), nn.BatchNorm2d(h), nn.GELU())
        self.dec3 = nn.Sequential(nn.ConvTranspose2d(h, h, 4, 2, 1), nn.BatchNorm2d(h), nn.GELU())
        self.dec2 = nn.Sequential(nn.ConvTranspose2d(h, h, 4, 2, 1), nn.BatchNorm2d(h), nn.GELU())
        self.dec1 = nn.Sequential(nn.ConvTranspose2d(h, d, 4, 2, 1))
    def forward(self, x):
        f = x.transpose(1, 2).reshape(-1, self.d, 16, 16)
        z = self.enc3(self.enc2(self.enc1(f)))
        out = self.dec1(self.dec2(self.dec3(z)))
        return F.normalize(out.reshape(-1, self.d, 256).transpose(1, 2), dim=-1)

@torch.inference_mode()
def extract_train_feats(dino, paths, bs=32):
    dl = DataLoader(DualImgDS(paths), batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    c2s, p2s, p5s = [], [], []
    for x2, x5 in dl:
        x2, x5 = x2.to(device, non_blocking=True), x5.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            d2 = dino.forward_features(x2)
            d5 = dino.forward_features(x5)
        c2s.append(F.normalize(d2["x_norm_clstoken"].float(), dim=-1).half().cpu())
        p2s.append(F.normalize(d2["x_norm_patchtokens"].float(), dim=-1).half().cpu())
        p5s.append(F.normalize(d5["x_norm_patchtokens"].float(), dim=-1).half().cpu())
    return torch.cat(c2s, 0), torch.cat(p2s, 0), torch.cat(p5s, 0)

@torch.inference_mode()
def score_global_batch(x_gpu, bank_gpu, topk):
    dist = 1.0 - torch.matmul(x_gpu, bank_gpu.T).max(dim=-1).values.float()
    tm = torch.topk(dist, k=topk, dim=-1).values.mean(dim=-1)
    q25 = torch.quantile(dist, 0.25, dim=-1)
    return tm.cpu().numpy(), (tm - q25).clamp(min=0.0).cpu().numpy()

@torch.inference_mode()
def score_global(pt_h, bank_gpu, topk):
    N = pt_h.shape[0]
    tm_all, q_all = np.zeros(N, np.float32), np.zeros(N, np.float32)
    for i in range(0, N, 32):
        tm, q = score_global_batch(pt_h[i:i+32].to(device), bank_gpu, topk)
        tm_all[i:i+32] = tm; q_all[i:i+32] = q
    return tm_all, q_all

@torch.inference_mode()
def build_vc_nb(tr_p_gpu, dim=768, rad=1):
    M = tr_p_gpu.shape[0]; ks = 2 * rad + 1
    x = tr_p_gpu.view(M, 16, 16, dim).permute(0, 3, 1, 2)
    x = F.pad(x, (rad, rad, rad, rad), mode="replicate")
    return x.unfold(2, ks, 1).unfold(3, ks, 1).permute(0, 2, 3, 4, 5, 1).reshape(M, 256, ks*ks, dim).contiguous()

@torch.inference_mode()
def score_vc_loo(tr_c_gpu, tr_p_gpu, tr_nb_gpu, dim=768, kv=16, topk=8):
    M = tr_c_gpu.shape[0]; kv_eff = min(kv, M - 1)
    sim_v = torch.matmul(tr_c_gpu, tr_c_gpu.T).float(); sim_v.fill_diagonal_(-2.0)
    top_v = torch.topk(sim_v, k=kv_eff, dim=-1).indices
    tm_loc = np.zeros(M, np.float32)
    for i in range(M):
        idx = top_v[i]; qb = tr_p_gpu[i].view(256, 1, dim)
        nb = tr_nb_gpu[idx].permute(1, 0, 2, 3).reshape(256, -1, dim).transpose(1, 2)
        dD = 1.0 - torch.bmm(qb, nb).squeeze(1).max(dim=-1).values.float()
        tm_loc[i] = float(torch.topk(dD, k=topk).values.mean().item())
    return tm_loc

def fit_one_student(X_tr, dim=768, hid=256, epochs=60, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    stu = Student2x2(d=dim, h=hid).to(device)
    opt = torch.optim.Adam(stu.parameters(), lr=1e-3)
    N = X_tr.shape[0]
    stu.train()
    for _ in range(epochs):
        perm = torch.randperm(N, device=device)
        for i in range(0, N, 32):
            xb = X_tr[perm[i:i+32]]
            loss = (1.0 - (stu(xb) * xb).sum(dim=-1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    stu.eval()
    return stu

@torch.inference_mode()
def eval_student_tensor(stu, p_h):
    M = p_h.shape[0]
    tm_a, q_a = np.zeros(M, np.float32), np.zeros(M, np.float32)
    for i in range(0, M, 64):
        xb = p_h[i:i+64].float().to(device)
        err = 1.0 - (stu(xb) * xb).sum(dim=-1)
        tm = torch.topk(err, k=8, dim=-1).values.mean(dim=-1)
        q25 = torch.quantile(err, 0.25, dim=-1)
        tm_a[i:i+64] = tm.cpu().numpy()
        q_a[i:i+64]  = (tm - q25).clamp(min=0.0).cpu().numpy()
    return tm_a, q_a

def train_student_and_oos_stats(tr_p2_h, dim=768, hid=256, epochs=60):
    X = tr_p2_h.float().to(device)
    mid = X.shape[0] // 2
    sA = fit_one_student(X[:mid], dim, hid, epochs, seed=42)
    sB = fit_one_student(X[mid:], dim, hid, epochs, seed=43)
    tm_B, q_B = eval_student_tensor(sA, tr_p2_h[mid:])
    tm_A, q_A = eval_student_tensor(sB, tr_p2_h[:mid])
    del sA, sB
    oos_tm = np.concatenate([tm_A, tm_B])
    oos_q  = np.concatenate([q_A, q_B])
    stu_full = fit_one_student(X, dim, hid, epochs, seed=42)
    return (float(np.mean(oos_tm)), float(np.std(oos_tm))+1e-6), (float(np.mean(oos_q)), float(np.std(oos_q))+1e-6), stu_full

@torch.inference_mode()
def stream_score_video(dino, stu, paths, b2_gpu, b5_gpu, tc_gpu, tp_gpu, tnb_gpu, dim=768, kv=16, bs=32):
    """Streaming batch-by-batch scoring: peak CPU RAM < 1 GB!"""
    dl = DataLoader(DualImgDS(paths), batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    N = len(paths); kv_eff = min(kv, tc_gpu.shape[0])
    g2_a, q2_a = np.zeros(N, np.float32), np.zeros(N, np.float32)
    g5_a, q5_a = np.zeros(N, np.float32), np.zeros(N, np.float32)
    vl_a, ro_a = np.zeros(N, np.float32), np.zeros(N, np.float32)
    st_a, sq_a = np.zeros(N, np.float32), np.zeros(N, np.float32)
    pos = 0
    for x2, x5 in dl:
        B = x2.shape[0]
        x2, x5 = x2.to(device, non_blocking=True), x5.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            d2 = dino.forward_features(x2)
            d5 = dino.forward_features(x5)
        c2 = F.normalize(d2["x_norm_clstoken"].float(), dim=-1).half()
        p2 = F.normalize(d2["x_norm_patchtokens"].float(), dim=-1).half()
        p5 = F.normalize(d5["x_norm_patchtokens"].float(), dim=-1).half()

        g2_a[pos:pos+B], q2_a[pos:pos+B] = score_global_batch(p2, b2_gpu, 8)
        g5_a[pos:pos+B], q5_a[pos:pos+B] = score_global_batch(p5, b5_gpu, 24)

        # Student on p2
        p2f = p2.float()
        err = 1.0 - (stu(p2f) * p2f).sum(dim=-1)
        stm = torch.topk(err, k=8, dim=-1).values.mean(dim=-1)
        sq25 = torch.quantile(err, 0.25, dim=-1)
        st_a[pos:pos+B] = stm.cpu().numpy()
        sq_a[pos:pos+B] = (stm - sq25).clamp(min=0.0).cpu().numpy()

        # VC-Local + r_onl
        top_v = torch.topk(torch.matmul(c2, tc_gpu.T).float(), k=kv_eff, dim=-1).indices
        for j in range(B):
            idx = top_v[j]; qi = p2[j]; qb = qi.view(256, 1, dim)
            dB = 1.0 - torch.matmul(qi, tp_gpu[idx].reshape(-1, dim).T).max(dim=-1).values.float()
            nb = tnb_gpu[idx].permute(1, 0, 2, 3).reshape(256, -1, dim).transpose(1, 2)
            dD = 1.0 - torch.bmm(qb, nb).squeeze(1).max(dim=-1).values.float()
            vl_a[pos+j] = float(torch.topk(dD, k=8).values.mean().item())
            ro_a[pos+j] = float(torch.median(dB) / (torch.median(dD) + 1e-6))
        pos += B
    return g2_a, q2_a, g5_a, q5_a, vl_a, ro_a, st_a, sq_a

def zstat(a): return float(np.mean(a)), float(np.std(a)) + 1e-6

aud = np.load(AUD_PATH, allow_pickle=False)
aud_sc, aud_vid, aud_y = aud["scene"], aud["video"], aud["y"].astype(int)
scenes = sorted(np.unique(aud_sc).tolist())

t0 = time.monotonic()
hub_dir = glob.glob(os.path.join(torch.hub.get_dir(), "*dinov2*"))[0]
dino = torch.hub.load(hub_dir, "dinov2_vitb14", source="local").eval().to(device)
DIM = 768

te_y_list, te_gq_list, te_sq_list = [], [], []
sc_rows = []

print("=== DRONE-ANOMALY DINOv2-B/14 (STREAMING LOW-RAM + 2-FOLD OOS STUDENT Z-SCORING) ===")
for sc in scenes:
    ts = time.monotonic()
    sc_slug = sc.replace(" ", "_")
    cpath = os.path.join(CACHE_DIR, f"{sc_slug}.npz")

    if os.path.exists(cpath):
        z = np.load(cpath, allow_pickle=False)
        n_v = int(z["n_vids"])
        sc_y, sc_gm, sc_f25s, sc_ag, sc_rec = [], [], [], [], []
        for vi in range(n_v):
            vym = z[f"y_{vi}"]; zGM = z[f"gm_{vi}"]; zFS = z[f"fs_{vi}"]; zAG = z[f"ag_{vi}"]; zS = z[f"rec_{vi}"]
            sc_y.append(vym); sc_gm.append(zGM); sc_f25s.append(zFS); sc_ag.append(zAG); sc_rec.append(zS)
            te_y_list.append(vym); te_gq_list.append(z[f"gq_{vi}"]); te_sq_list.append(z[f"sq_{vi}"])
        yc = np.concatenate(sc_y)
        r_sc = dict(scene=sc, gm=100*roc_auc_score(yc, np.concatenate(sc_gm)),
                    recon=100*roc_auc_score(yc, np.concatenate(sc_rec)),
                    fix25_s=100*roc_auc_score(yc, np.concatenate(sc_f25s)),
                    aerogate=100*roc_auc_score(yc, np.concatenate(sc_ag)))
        sc_rows.append(r_sc)
        print(f"  [{sc:22s}] [CACHED] GM={r_sc['gm']:5.2f} Recon={r_sc['recon']:5.2f} Fix25+S={r_sc['fix25_s']:5.2f} AeroGate={r_sc['aerogate']:5.2f}")
        continue

    rng = np.random.default_rng(42)
    sc_dir = os.path.join(DATA_ROOT, sc)
    tr_dirs, te_dirs = [], []
    for r, _, fs in os.walk(sc_dir):
        if any(f.lower().endswith((".jpg",".png",".jpeg")) for f in fs):
            par = os.path.basename(os.path.dirname(r))
            if par == "train": tr_dirs.append(r)
            elif par == "test": te_dirs.append(r)
    tr_dirs.sort(key=nat_key); te_dirs.sort(key=nat_key)

    fit_pool = []
    for td in tr_dirs:
        imgs = sorted([os.path.join(td, f) for f in os.listdir(td) if f.lower().endswith((".jpg",".png",".jpeg"))], key=nat_key)
        fit_pool.extend(imgs)

    M = min(360, len(fit_pool))
    fit_paths = [fit_pool[i] for i in np.linspace(0, len(fit_pool)-1, M, dtype=int)]
    tr_c2, tr_p2, tr_p5 = extract_train_feats(dino, fit_paths, bs=32)

    flat2, flat5 = tr_p2.reshape(-1, DIM), tr_p5.reshape(-1, DIM)
    b2_gpu = flat2[rng.choice(flat2.shape[0], size=min(8192, flat2.shape[0]), replace=False)].to(device)
    b5_gpu = flat5[rng.choice(flat5.shape[0], size=min(16384, flat5.shape[0]), replace=False)].to(device)
    tc_gpu, tp_gpu = tr_c2.to(device), tr_p2.to(device)
    tnb_gpu = build_vc_nb(tp_gpu, DIM, 1)

    tr_g2, tr_q2 = score_global(tr_p2, b2_gpu, 8)
    tr_g5, tr_q5 = score_global(tr_p5, b5_gpu, 24)
    tr_vl = score_vc_loo(tc_gpu, tp_gpu, tnb_gpu, DIM, 16, 8)
    mu_g2, sd_g2 = zstat(tr_g2); mu_q2, sd_q2 = zstat(tr_q2)
    mu_g5, sd_g5 = zstat(tr_g5); mu_q5, sd_q5 = zstat(tr_q5)
    mu_vl, sd_vl = zstat(tr_vl)

    del tr_p5, flat2, flat5; gc.collect()

    (mu_st, sd_st), (mu_sq, sd_sq), stu_full = train_student_and_oos_stats(tr_p2, dim=DIM, hid=256, epochs=60)
    del tr_c2, tr_p2; gc.collect()

    m = (aud_sc == sc)
    v_order = []
    for v in aud_vid[m]:
        if not v_order or v_order[-1] != v: v_order.append(v)

    save_dict = {"n_vids": np.int32(len(v_order))}
    sc_y, sc_gm, sc_f25s, sc_ag, sc_rec = [], [], [], [], []
    for vi, vname in enumerate(v_order):
        ym = aud_y[(aud_sc == sc) & (aud_vid == vname)]
        matched = next(d for d in te_dirs if os.path.relpath(d, sc_dir).replace("\\","/").replace("/test/","_test_") == vname)
        imgs = sorted([os.path.join(matched, f) for f in os.listdir(matched) if f.lower().endswith((".jpg",".png",".jpeg"))], key=nat_key)
        L = min(len(imgs), len(ym))
        vym = ym[:L]

        g2, q2, g5, q5, vl, r_onl, stm, sq = stream_score_video(
            dino, stu_full, imgs[:L], b2_gpu, b5_gpu, tc_gpu, tp_gpu, tnb_gpu, dim=DIM, kv=16, bs=32
        )
        zM  = 0.5 * ((g2 - mu_g2)/sd_g2 + (g5 - mu_g5)/sd_g5)
        zqM = 0.5 * ((q2 - mu_q2)/sd_q2 + (q5 - mu_q5)/sd_q5)
        zV  = (vl - mu_vl) / sd_vl
        zS  = (stm - mu_st) / sd_st
        wV  = 0.45 * sig((r_onl - 0.78) / 0.03)
        zGM = (1.0 - wV) * zM + wV * zV
        zAG = 0.70 * zGM + 0.30 * zS
        zFS = 0.70 * (0.75 * zM + 0.25 * zV) + 0.30 * zS
        gq  = (1.0 - wV) * zqM + wV * zV
        sqz = (sq - mu_sq) / sd_sq

        sc_y.append(vym); sc_gm.append(zGM); sc_f25s.append(zFS); sc_ag.append(zAG); sc_rec.append(zS)
        te_y_list.append(vym); te_gq_list.append(gq); te_sq_list.append(sqz)
        save_dict[f"y_{vi}"]   = vym.astype(np.int8)
        save_dict[f"gm_{vi}"]  = zGM.astype(np.float32)
        save_dict[f"fs_{vi}"]  = zFS.astype(np.float32)
        save_dict[f"ag_{vi}"]  = zAG.astype(np.float32)
        save_dict[f"rec_{vi}"] = zS.astype(np.float32)
        save_dict[f"gq_{vi}"]  = gq.astype(np.float32)
        save_dict[f"sq_{vi}"]  = sqz.astype(np.float32)

    np.savez_compressed(cpath, **save_dict)
    yc = np.concatenate(sc_y)
    r_sc = dict(scene=sc,
                gm=100*roc_auc_score(yc, np.concatenate(sc_gm)),
                recon=100*roc_auc_score(yc, np.concatenate(sc_rec)),
                fix25_s=100*roc_auc_score(yc, np.concatenate(sc_f25s)),
                aerogate=100*roc_auc_score(yc, np.concatenate(sc_ag)))
    sc_rows.append(r_sc)
    print(f"  [{sc:22s}] GM={r_sc['gm']:5.2f} Recon={r_sc['recon']:5.2f} Fix25+S={r_sc['fix25_s']:5.2f} AeroGate={r_sc['aerogate']:5.2f} ({time.monotonic()-ts:.1f}s)", flush=True)
    del b2_gpu, b5_gpu, tc_gpu, tp_gpu, tnb_gpu, stu_full
    gc.collect(); torch.cuda.empty_cache()

print(f"  >>> 7-SCENE MEAN (DINOv2-B/14 OOS Z) | GM={np.mean([r['gm'] for r in sc_rows]):.2f} Recon={np.mean([r['recon'] for r in sc_rows]):.2f} Fix25+S={np.mean([r['fix25_s'] for r in sc_rows]):.2f} AeroGate={np.mean([r['aerogate'] for r in sc_rows]):.2f}")

d_ys_list = [y[::16] for y in te_y_list]
d_raw_events = [(vi, st_f, ed_f) for vi, yv in enumerate(te_y_list) for st_f, ed_f in extract_events(yv)]
te_heads = build_alert_heads(te_gq_list, te_sq_list, stride=16)

out_rows = []
for B in (5.0, 10.0, 20.0):
    print(f"\n[DINOv2-B/14 Protocol B | Budget <= {B:.0f} FA/1k]")
    print(f"  {'Method':10s} | {'Thr':>7s} {'FA/1k':>6s} {'FP_dec':>6s} {'FP_ons':>6s} | {'T0-5':>5s} {'R@1s':>5s} {'Det':>5s} {'NT':>3s} {'MedD':>6s}")
    dly_map = {}
    for mname in ["Gate-only", "Recon-only", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"]:
        thr = strict_thr_arr(np.concatenate([s[y == 0] for y, s in zip(d_ys_list, te_heads[mname])]), B)
        res, ev_dly = eval_drone_with_thr(d_ys_list, d_raw_events, te_heads[mname], thr)
        dly_map[mname] = ev_dly
        print(f"  {mname:10s} | {thr:7.3f} {res['fa1k']:6.2f} {res['fp_dec']:6d} {res['fp_ons']:6d} | {res['t05']:2d}/26 {res['r1']:2d}/26 {res['det']:2d}/26 {res['new_trig']:3d} {res['medd']:5.2f}s")
        out_rows.append(dict(target_fa1k=B, method=mname, **res))
    both = (~np.isnan(dly_map["A1"])) & (~np.isnan(dly_map["A8"]))
    if np.any(both):
        diff = dly_map["A8"][both] - dly_map["A1"][both]
        print(f"  Paired A8 vs A1: joint={int(np.sum(both))} | A8 earlier={int(np.sum(diff<-1e-9))} | tied={int(np.sum(np.abs(diff)<=1e-9))} | A8 later={int(np.sum(diff>1e-9))} | med_diff={float(np.median(diff)):.3f}s")

with open(os.path.join(OUT, "scenes_dinov2_vitb14_oos_fixed.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(sc_rows[0].keys())); w.writeheader(); w.writerows(sc_rows)
with open(os.path.join(OUT, "alerts_dinov2_vitb14_oos_fixed.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys())); w.writeheader(); w.writerows(out_rows)
print(f"\nDONE in {time.monotonic()-t0:.1f}s! Saved to {OUT}/alerts_dinov2_vitb14_oos_fixed.csv")
