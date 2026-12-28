import os, glob, re, time, csv, json, gc
import cv2, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score

UIT_TRAIN = "/root/autodl-tmp/uav_work/UIT-ADrone/train/frames"
UIT_TEST  = "/root/autodl-tmp/uav_work/UIT-ADrone/test/frames"
UIT_MASK  = "/root/autodl-tmp/uav_work/UIT-ADrone/test/test_frame_mask"
UIT_CACHE = "outputs_paper_final/uit_adrone_cache"
OUT       = "outputs_paper_final/stage2_3_uit_gpu"
os.makedirs(OUT, exist_ok=True)

nat_key = lambda s: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

tf224 = T.Compose([T.Resize((224,224)), T.ToTensor(), T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])
tf518 = T.Compose([T.Resize((518,518)), T.ToTensor(), T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])

class DualImgDS(Dataset):
    def __init__(self, paths): self.paths = paths
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        bgr = cv2.imread(self.paths[i])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else np.zeros((224,224,3), np.uint8)
        img = Image.fromarray(rgb)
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

def build_alert_heads(gq_list, sq_list, beta=0.05, delta=2.0):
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
        G = gq.astype(np.float64)
        S = sq.astype(np.float64)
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

def eval_uit_with_thr(u_y_list, u_events, ss_list, thr):
    fp_dec = sum(int(np.sum((ss > thr) & (ys == 0))) for ys, ss in zip(u_y_list, ss_list))
    n_norm = sum(int(np.sum(ys == 0)) for ys in u_y_list)
    fp_ons = sum(count_fp_onsets(ys, (ss > thr).astype(int)) for ys, ss in zip(u_y_list, ss_list))
    N = len(u_events)
    det_a = np.zeros(N, np.int32); nt_a = np.zeros(N, np.int32)
    r1_a  = np.zeros(N, np.int32); r5_a = np.zeros(N, np.int32)
    dly_a = np.full(N, np.nan, np.float64)
    for ei, (vi, st_f, ed_f, is_f0) in enumerate(u_events):
        al = (ss_list[vi] > thr)
        prev_al = np.concatenate([[False], al[:-1]])
        if np.any((al & (~prev_al))[st_f:ed_f+1]):
            nt_a[ei] = 1
        hits = np.where(al[st_f:ed_f+1])[0]
        if len(hits) > 0:
            det_a[ei] = 1
            d_sec = int(hits[0]) / 6.0
            dly_a[ei] = d_sec
            if d_sec <= 1.0 + 1e-9: r1_a[ei] = 1
            if d_sec <= 5.0 + 1e-9: r5_a[ei] = 1
    ev_mid = np.array([not e[3] for e in u_events], dtype=bool)
    res = dict(
        thr=thr, fa1k=1000.0*fp_dec/max(1, n_norm), fp_dec=fp_dec, n_norm=n_norm, fp_ons=fp_ons,
        det=int(det_a.sum()), nt=int(nt_a.sum()), r1=int(r1_a.sum()),
        mid_det=int(det_a[ev_mid].sum()), mid_nt=int(nt_a[ev_mid].sum()),
        mid_r1=int(r1_a[ev_mid].sum()), mid_r5=int(r5_a[ev_mid].sum()),
    )
    return res, dict(det=det_a, nt=nt_a, r1=r1_a, r5=r5_a, dly=dly_a)

def paired_and_bootstrap(ev_a, ev_b, u_events, n_vids, n_boot=20000):
    ev_vi  = np.array([e[0] for e in u_events], dtype=np.int32)
    ev_mid = np.array([not e[3] for e in u_events], dtype=bool)
    both = (ev_a["det"] == 1) & (ev_b["det"] == 1)
    diff = ev_b["dly"][both] - ev_a["dly"][both]
    lat = dict(
        n_joint=int(len(diff)),
        b_earlier=int(np.sum(diff < -1e-9)),
        tied=int(np.sum(np.abs(diff) <= 1e-9)),
        b_later=int(np.sum(diff > 1e-9)),
        med_diff_s=float(np.median(diff)) if len(diff) else None,
    )
    rng = np.random.default_rng(2026)
    idx = rng.integers(0, n_vids, size=(n_boot, n_vids))
    def boot_ci(arr_diff, mid_only=False):
        if mid_only:
            vn = np.bincount(ev_vi[ev_mid], weights=arr_diff[ev_mid], minlength=n_vids).astype(np.float64)
            vd = np.bincount(ev_vi[ev_mid], minlength=n_vids).astype(np.float64)
        else:
            vn = np.bincount(ev_vi, weights=arr_diff, minlength=n_vids).astype(np.float64)
            vd = np.bincount(ev_vi, minlength=n_vids).astype(np.float64)
        vals = 100.0 * vn[idx].sum(axis=1) / np.maximum(1.0, vd[idx].sum(axis=1))
        pt = 100.0 * float(vn.sum()) / max(1.0, float(vd.sum()))
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return pt, float(lo), float(hi)
    return lat, dict(
        det=boot_ci(ev_b["det"] - ev_a["det"], False),
        nt=boot_ci(ev_b["nt"] - ev_a["nt"], False),
        r1=boot_ci(ev_b["r1"] - ev_a["r1"], False),
        mid_det=boot_ci(ev_b["det"] - ev_a["det"], True),
        mid_r1=boot_ci(ev_b["r1"] - ev_a["r1"], True),
        mid_r5=boot_ci(ev_b["r5"] - ev_a["r5"], True),
    )

class Student2x2(nn.Module):
    def __init__(self, d=384, h=256):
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
def build_vc_nb(tr_p_gpu, dim, rad=1):
    M = tr_p_gpu.shape[0]; ks = 2 * rad + 1
    x = tr_p_gpu.view(M, 16, 16, dim).permute(0, 3, 1, 2)
    x = F.pad(x, (rad, rad, rad, rad), mode="replicate")
    return x.unfold(2, ks, 1).unfold(3, ks, 1).permute(0, 2, 3, 4, 5, 1).reshape(M, 256, ks*ks, dim).contiguous()

@torch.inference_mode()
def score_vc_loo(tr_c_gpu, tr_p_gpu, tr_nb_gpu, dim, kv=16, topk=8):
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

def fit_one_student(X_tr, dim, hid=256, epochs=60, seed=42):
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

def train_student_oos_video_disjoint(tr_p2_h, vid_ids, dim, hid=256, epochs=60):
    """2-fold video-disjoint OOS student z-scoring strictly inside the fit set."""
    X = tr_p2_h.float().to(device)
    uniq_v = np.unique(vid_ids)
    foldA_v = set(uniq_v[0::2].tolist())
    mA = np.array([v in foldA_v for v in vid_ids], dtype=bool)
    mB = ~mA
    sA = fit_one_student(X[mA], dim, hid, epochs, seed=42)
    sB = fit_one_student(X[mB], dim, hid, epochs, seed=43)
    tm_B, q_B = eval_student_tensor(sA, tr_p2_h[mB])
    tm_A, q_A = eval_student_tensor(sB, tr_p2_h[mA])
    del sA, sB
    oos_tm = np.concatenate([tm_A, tm_B])
    oos_q  = np.concatenate([q_A, q_B])
    stu_full = fit_one_student(X, dim, hid, epochs, seed=42)
    return (float(np.mean(oos_tm)), float(np.std(oos_tm))+1e-6), (float(np.mean(oos_q)), float(np.std(oos_q))+1e-6), stu_full

@torch.inference_mode()
def stream_score_video(dino, stu, paths, b2_gpu, b5_gpu, tc_gpu, tp_gpu, tnb_gpu, dim, kv=16, bs=48):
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

        p2f = p2.float()
        err = 1.0 - (stu(p2f) * p2f).sum(dim=-1)
        stm = torch.topk(err, k=8, dim=-1).values.mean(dim=-1)
        sq25 = torch.quantile(err, 0.25, dim=-1)
        st_a[pos:pos+B] = stm.cpu().numpy()
        sq_a[pos:pos+B] = (stm - sq25).clamp(min=0.0).cpu().numpy()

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

def list_imgs(vdir):
    return sorted([os.path.join(vdir, f) for f in os.listdir(vdir) if f.lower().endswith((".jpg",".png",".jpeg"))], key=nat_key)

def load_test_videos():
    vnames = sorted([d for d in os.listdir(UIT_TEST) if os.path.isdir(os.path.join(UIT_TEST, d))], key=nat_key)
    vids = []
    for vn in vnames:
        imgs = list_imgs(os.path.join(UIT_TEST, vn))
        cp = os.path.join(UIT_CACHE, f"{vn}.npz")
        if os.path.exists(cp):
            y = np.load(cp)["y"].astype(int)
        else:
            y = np.load(os.path.join(UIT_MASK, f"{vn}.npy")).astype(int)
        L = min(len(imgs), len(y))
        vids.append((vn, imgs[:L], y[:L]))
    return vids

def run_uit_experiment(tag, backbone_name, dim, bs_infer, official_protA=False):
    t0 = time.monotonic()
    cdir = os.path.join(OUT, f"cache_{tag}")
    os.makedirs(cdir, exist_ok=True)
    print(f"\n=========================================================================")
    print(f" RUNNING {tag} | Backbone={backbone_name} (d={dim}) | OfficialProtA={official_protA}")
    print(f"=========================================================================", flush=True)

    tr_vnames = sorted([d for d in os.listdir(UIT_TRAIN) if os.path.isdir(os.path.join(UIT_TRAIN, d))], key=nat_key)
    if official_protA:
        rng_sp = np.random.default_rng(42)
        perm = rng_sp.permutation(len(tr_vnames))
        cal_idx = set(perm[:8].tolist())  # 8 held-out disjoint normal training videos (~20%)
        fit_vnames = [v for i, v in enumerate(tr_vnames) if i not in cal_idx]
        cal_vnames = [v for i, v in enumerate(tr_vnames) if i in cal_idx]
    else:
        fit_vnames = tr_vnames
        cal_vnames = []

    print(f"  Official Train Videos: total={len(tr_vnames)} | fit={len(fit_vnames)} | held-out cal={len(cal_vnames)}", flush=True)

    # Check if all videos (cal + test) are already cached
    te_vids = load_test_videos()
    need_gpu = any(not os.path.exists(os.path.join(cdir, f"te_{vn}.npz")) for vn, _, _ in te_vids) or \
               any(not os.path.exists(os.path.join(cdir, f"cal_{vn}.npz")) for vn in cal_vnames)

    if need_gpu:
        hub_dir = glob.glob(os.path.join(torch.hub.get_dir(), "*dinov2*"))[0]
        dino = torch.hub.load(hub_dir, backbone_name, source="local").eval().to(device)

        fit_paths, fit_vids = [], []
        for vi, vn in enumerate(fit_vnames):
            imgs = list_imgs(os.path.join(UIT_TRAIN, vn))
            idx = np.linspace(0, len(imgs)-1, min(24, len(imgs)), dtype=int)
            fit_paths.extend([imgs[k] for k in idx])
            fit_vids.extend([vi] * len(idx))
        print(f"  Extracting {len(fit_paths)} sampled fit frames...", flush=True)
        tr_c2, tr_p2, tr_p5 = extract_train_feats(dino, fit_paths, bs=32)

        rng = np.random.default_rng(42)
        flat2, flat5 = tr_p2.reshape(-1, dim), tr_p5.reshape(-1, dim)
        b2_gpu = flat2[rng.choice(flat2.shape[0], size=min(16384, flat2.shape[0]), replace=False)].to(device)
        b5_gpu = flat5[rng.choice(flat5.shape[0], size=min(32768, flat5.shape[0]), replace=False)].to(device)
        tc_gpu, tp_gpu = tr_c2.to(device), tr_p2.to(device)
        tnb_gpu = build_vc_nb(tp_gpu, dim, 1)

        tr_g2, tr_q2 = score_global(tr_p2, b2_gpu, 8)
        tr_g5, tr_q5 = score_global(tr_p5, b5_gpu, 24)
        tr_vl = score_vc_loo(tc_gpu, tp_gpu, tnb_gpu, dim, 16, 8)
        mu_g2, sd_g2 = zstat(tr_g2); mu_q2, sd_q2 = zstat(tr_q2)
        mu_g5, sd_g5 = zstat(tr_g5); mu_q5, sd_q5 = zstat(tr_q5)
        mu_vl, sd_vl = zstat(tr_vl)
        del tr_p5, flat2, flat5; gc.collect()

        (mu_st, sd_st), (mu_sq, sd_sq), stu_full = train_student_oos_video_disjoint(
            tr_p2, np.array(fit_vids), dim=dim, hid=256, epochs=60
        )
        del tr_c2, tr_p2; gc.collect()
        print(f"  Fit ready ({time.monotonic()-t0:.1f}s). Scoring cal ({len(cal_vnames)}) & test ({len(te_vids)}) videos...", flush=True)

        # Score held-out normal training calibration videos
        for ci, vn in enumerate(cal_vnames):
            cp = os.path.join(cdir, f"cal_{vn}.npz")
            if os.path.exists(cp): continue
            imgs = list_imgs(os.path.join(UIT_TRAIN, vn))
            g2, q2, g5, q5, vl, r_onl, stm, sq = stream_score_video(
                dino, stu_full, imgs, b2_gpu, b5_gpu, tc_gpu, tp_gpu, tnb_gpu, dim=dim, kv=16, bs=bs_infer
            )
            zqM = 0.5 * ((q2 - mu_q2)/sd_q2 + (q5 - mu_q5)/sd_q5)
            zV  = (vl - mu_vl) / sd_vl
            wV  = 0.45 * sig((r_onl - 0.78) / 0.03)
            gq  = (1.0 - wV) * zqM + wV * zV
            sqz = (sq - mu_sq) / sd_sq
            np.savez_compressed(cp, gq=gq.astype(np.float32), sq=sqz.astype(np.float32))
            print(f"    [CAL {ci+1:2d}/{len(cal_vnames)}] {vn} ({len(imgs)} frames, {time.monotonic()-t0:.0f}s)", flush=True)

        # Score 51 test videos
        for ti, (vn, imgs, vym) in enumerate(te_vids):
            cp = os.path.join(cdir, f"te_{vn}.npz")
            if os.path.exists(cp): continue
            g2, q2, g5, q5, vl, r_onl, stm, sq = stream_score_video(
                dino, stu_full, imgs, b2_gpu, b5_gpu, tc_gpu, tp_gpu, tnb_gpu, dim=dim, kv=16, bs=bs_infer
            )
            zM  = 0.5 * ((g2 - mu_g2)/sd_g2 + (g5 - mu_g5)/sd_g5)
            zqM = 0.5 * ((q2 - mu_q2)/sd_q2 + (q5 - mu_q5)/sd_q5)
            zV  = (vl - mu_vl) / sd_vl
            zS  = (stm - mu_st) / sd_st
            wV  = 0.45 * sig((r_onl - 0.78) / 0.03)
            zGM = (1.0 - wV) * zM + wV * zV
            zF25M = 0.75 * zM + 0.25 * zV
            zAG = 0.70 * zGM + 0.30 * zS
            zFS = 0.70 * zF25M + 0.30 * zS
            gq  = (1.0 - wV) * zqM + wV * zV
            sqz = (sq - mu_sq) / sd_sq
            np.savez_compressed(
                cp, y=vym.astype(np.int8), zM=zM.astype(np.float32), zV=zV.astype(np.float32),
                zF25M=zF25M.astype(np.float32), zGM=zGM.astype(np.float32), zS=zS.astype(np.float32),
                zFS=zFS.astype(np.float32), zAG=zAG.astype(np.float32),
                gq=gq.astype(np.float32), sq=sqz.astype(np.float32)
            )
            if (ti + 1) % 5 == 0 or (ti + 1) == len(te_vids):
                print(f"    [TEST {ti+1:2d}/{len(te_vids)}] {vn} ({len(imgs)} frames, elapsed {time.monotonic()-t0:.0f}s)", flush=True)

        del dino, stu_full, b2_gpu, b5_gpu, tc_gpu, tp_gpu, tnb_gpu
        gc.collect(); torch.cuda.empty_cache()

    # Load all cached scores for full evaluation
    cal_gq_list, cal_sq_list = [], []
    for vn in cal_vnames:
        z = np.load(os.path.join(cdir, f"cal_{vn}.npz"))
        cal_gq_list.append(z["gq"]); cal_sq_list.append(z["sq"])

    u_y_list, te_gq_list, te_sq_list = [], [], []
    keys_rank = ["zM", "zV", "zF25M", "zGM", "zS", "zFS", "zAG"]
    rank_lists = {k: [] for k in keys_rank}
    for vn, _, _ in te_vids:
        z = np.load(os.path.join(cdir, f"te_{vn}.npz"))
        u_y_list.append(z["y"].astype(int))
        te_gq_list.append(z["gq"]); te_sq_list.append(z["sq"])
        for k in keys_rank: rank_lists[k].append(z[k])

    y_all = np.concatenate(u_y_list)
    print(f"\n  --- FRAME-LEVEL RANKING ({tag}, {len(y_all)} frames, {len(te_vids)} videos) ---")
    rank_summary = {}
    for k, label in [("zM","Global"), ("zV","Local"), ("zF25M","Fix25(Mem)"), ("zGM","GatedMem"),
                     ("zS","Recon-only"), ("zFS","Fix25+Recon"), ("zAG","AeroGate")]:
        s_all = np.concatenate(rank_lists[k])
        p_auc = 100.0 * roc_auc_score(y_all, s_all)
        p_ap  = 100.0 * average_precision_score(y_all, s_all)
        v_aucs = [100.0 * roc_auc_score(yv, sv) for yv, sv in zip(u_y_list, rank_lists[k]) if yv.min() < yv.max()]
        v_mean = float(np.mean(v_aucs))
        rank_summary[label] = dict(pooled_auroc=p_auc, pooled_ap=p_ap, vid44_auroc=v_mean)
        print(f"    {label:12s} | Pooled AUROC={p_auc:6.2f}% | AP={p_ap:6.2f}% | 44-Vid Mean={v_mean:6.2f}%")

    u_events = [(vi, st_f, ed_f, st_f == 0) for vi, yv in enumerate(u_y_list) for st_f, ed_f in extract_events(yv)]
    te_heads  = build_alert_heads(te_gq_list, te_sq_list)
    cal_heads = build_alert_heads(cal_gq_list, cal_sq_list) if official_protA else None

    prots = (["ProtocolA_OfficialTrain", "ProtocolB_Matched"] if official_protA else ["ProtocolB_Matched"])
    alert_rows = []
    stats_out = dict(tag=tag, backbone=backbone_name, official_protA=official_protA,
                     n_cal_videos=len(cal_vnames), n_cal_decisions=sum(len(x) for x in cal_gq_list),
                     ranking=rank_summary, paired={})

    for prot in prots:
        print(f"\n  ================ {tag} | {prot} (N_cal={stats_out['n_cal_decisions']}) ================")
        stats_out["paired"][prot] = {}
        for B in (5.0, 10.0, 20.0):
            print(f"\n    [Target {B:.0f} FA/1k]")
            print(f"    {'Method':10s} | {'Thr':>7s} {'ObsFA/1k':>8s} {'FP_dec':>6s} {'FP_ons':>6s} | {'Det':>4s} {'NT':>4s} {'R@1s':>4s} | {'mDet':>4s} {'mNT':>4s} {'mR1':>4s} {'mR5':>4s}")
            ev_map = {}
            for mname in ["Gate-only", "Recon-only", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"]:
                if prot == "ProtocolA_OfficialTrain":
                    thr = strict_thr_arr(np.concatenate(cal_heads[mname]), B)
                else:
                    thr = strict_thr_arr(np.concatenate([s[y == 0] for y, s in zip(u_y_list, te_heads[mname])]), B)
                res, evd = eval_uit_with_thr(u_y_list, u_events, te_heads[mname], thr)
                ev_map[mname] = evd
                print(f"    {mname:10s} | {thr:7.3f} {res['fa1k']:8.2f} {res['fp_dec']:6d} {res['fp_ons']:6d} | {res['det']:4d} {res['nt']:4d} {res['r1']:4d} | {res['mid_det']:4d} {res['mid_nt']:4d} {res['mid_r1']:4d} {res['mid_r5']:4d}")
                alert_rows.append(dict(tag=tag, protocol=prot, target_fa1k=B, method=mname, **res))

            lat, cis = paired_and_bootstrap(ev_map["A1"], ev_map["A8"], u_events, len(te_vids))
            print(f"    Paired A8 vs A1: joint={lat['n_joint']} | earlier={lat['b_earlier']} | tied={lat['tied']} | later={lat['b_later']} | med_diff={lat['med_diff_s']:.3f}s")
            print(f"    Boot 95% CI (A8-A1): Det={cis['det'][0]:+.2f} [{cis['det'][1]:+.2f},{cis['det'][2]:+.2f}] | mDet={cis['mid_det'][0]:+.2f} [{cis['mid_det'][1]:+.2f},{cis['mid_det'][2]:+.2f}] | mR5={cis['mid_r5'][0]:+.2f} [{cis['mid_r5'][1]:+.2f},{cis['mid_r5'][2]:+.2f}]")
            stats_out["paired"][prot][f"{int(B)}"] = dict(lat=lat, cis=cis)

    with open(os.path.join(OUT, f"alerts_{tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(alert_rows[0].keys())); w.writeheader(); w.writerows(alert_rows)
    with open(os.path.join(OUT, f"summary_{tag}.json"), "w") as f:
        json.dump(stats_out, f, indent=2)
    print(f"\n  Finished {tag} in {time.monotonic()-t0:.1f}s!", flush=True)

if __name__ == "__main__":
    # B2: Official Normal-Train Protocol A on UIT-ADrone (DINOv2-S/14, 33 fit / 8 held-out cal videos)
    run_uit_experiment("B2_uit_vits14_official_protA", "dinov2_vits14", dim=384, bs_infer=64, official_protA=True)
    # B3: Second Frozen Backbone on UIT-ADrone (DINOv2-B/14, full 41 train videos -> 984 frames)
    run_uit_experiment("B3_uit_vitb14_full",           "dinov2_vitb14", dim=768, bs_infer=32, official_protA=False)
