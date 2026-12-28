import os, glob, re, time, json
import cv2, numpy as np, torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

DATA_ROOT = "/root/autodl-tmp/uav_work/uav-paper1-early-vad/data/Drone-Anomaly/Drone-Anomaly"
OUT_DIR = "outputs_paper_final"
os.makedirs(OUT_DIR, exist_ok=True)
nat_key = lambda s: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dino = torch.hub.load(glob.glob(os.path.join(torch.hub.get_dir(), "*dinov2*"))[0], "dinov2_vits14", source="local").eval().to(device)
n_params_m = sum(p.numel() for p in dino.parameters()) / 1e6

tf224 = T.Compose([T.Resize((224,224)), T.ToTensor(), T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])
tf518 = T.Compose([T.Resize((518,518)), T.ToTensor(), T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])

def compute_eer(y_true, y_score):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float(0.5 * (fpr[idx] + fnr[idx]) * 100.0)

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
    # pt_gpu: [B, P, 384] half/float, bank_gpu: [M, 384] half
    sim = torch.matmul(pt_gpu, bank_gpu.T)  # [B, P, M]
    dist = 1.0 - sim.max(dim=-1).values.float()  # [B, P]
    tm = torch.topk(dist, k=topk, dim=-1).values.mean(dim=-1)
    q25 = torch.quantile(dist, 0.25, dim=-1)
    return tm.cpu().numpy(), (tm - q25).clamp(min=0.0).cpu().numpy()

@torch.inference_mode()
def build_vc_nb(tr_pt_h, rad=1):
    # tr_pt_h: [M, 256, 384] half -> [M, 256, 9, 384] half on GPU
    M = tr_pt_h.shape[0]
    ksize = 2 * rad + 1
    x = tr_pt_h.to(device).view(M, 16, 16, 384).permute(0, 3, 1, 2)
    x = F.pad(x, (rad, rad, rad, rad), mode="replicate")
    return x.unfold(2, ksize, 1).unfold(3, ksize, 1).permute(0, 2, 3, 4, 5, 1).reshape(M, 256, ksize*ksize, 384).contiguous()

@torch.inference_mode()
def score_vc_local_batch(te_cls_h, te_pt_h, tr_cls_h, tr_nb_h, kv=16, topk=8, leave_self=False):
    B, M = te_cls_h.shape[0], tr_cls_h.shape[0]
    kv_eff = min(kv, M - (1 if leave_self else 0))
    sim_v = torch.matmul(te_cls_h, tr_cls_h.T).float()  # [B, M]
    if leave_self:
        sim_v.fill_diagonal_(-2.0)
    top_v = torch.topk(sim_v, k=kv_eff, dim=-1).indices  # [B, kv]
    con = np.zeros(B, dtype=np.float32)
    for i in range(B):
        nb = tr_nb_h[top_v[i]].permute(1, 0, 2, 3).reshape(256, -1, 384)  # [256, kv*9, 384] half
        q  = te_pt_h[i].view(256, 1, 384)                                  # [256, 1, 384] half
        max_sim = torch.bmm(q, nb.transpose(1, 2)).squeeze(1).max(dim=-1).values.float()  # [256]
        dist = 1.0 - max_sim
        tm = float(torch.topk(dist, k=topk).values.mean().item())
        con[i] = max(0.0, tm - float(torch.quantile(dist, 0.25).item()))
    return con

@torch.inference_mode()
def run_video_stride1(img_paths, b2_h, b5_h, tr_c2_h, tr_nb_h):
    N = len(img_paths)
    r2 = np.zeros(N, np.float32); q2 = np.zeros(N, np.float32); vl = np.zeros(N, np.float32)
    r5 = np.zeros(N, np.float32); q5 = np.zeros(N, np.float32)
    tg2, tg5, tgvl = 0.0, 0.0, 0.0

    # Pass 1: 224x224 + Glob224 + VCLoc
    for i in range(0, N, 64):
        bp = img_paths[i:i+64]
        xs = [tf224(Image.fromarray(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))) for p in bp]
        x = torch.stack(xs, 0).to(device)
        torch.cuda.synchronize(); t0 = time.monotonic()
        d = dino.forward_features(x)
        c = F.normalize(d["x_norm_clstoken"], dim=-1).half()
        pt = F.normalize(d["x_norm_patchtokens"], dim=-1).half()
        rr, qq = score_global_batch(pt, b2_h, topk=8)
        torch.cuda.synchronize(); t1 = time.monotonic()
        vv = score_vc_local_batch(c, pt, tr_c2_h, tr_nb_h, kv=16, topk=8, leave_self=False)
        torch.cuda.synchronize(); t2 = time.monotonic()
        tg2 += (t1 - t0); tgvl += (t2 - t1)
        r2[i:i+len(bp)] = rr; q2[i:i+len(bp)] = qq; vl[i:i+len(bp)] = vv

    # Pass 2: 518x518 + Glob518
    for i in range(0, N, 16):
        bp = img_paths[i:i+16]
        xs = [tf518(Image.fromarray(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))) for p in bp]
        x = torch.stack(xs, 0).to(device)
        torch.cuda.synchronize(); t0 = time.monotonic()
        pt = F.normalize(dino.forward_features(x)["x_norm_patchtokens"], dim=-1).half()
        rr, qq = score_global_batch(pt, b5_h, topk=16)
        torch.cuda.synchronize(); t1 = time.monotonic()
        tg5 += (t1 - t0)
        r5[i:i+len(bp)] = rr; q5[i:i+len(bp)] = qq

    return r2, q2, r5, q5, vl, tg2, tg5, tgvl

scenes = sorted([d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d))])
rng = np.random.default_rng(42)
torch.cuda.reset_peak_memory_stats()
t_all = time.monotonic()

print(f"{'Scene (Stride=1 ALL 35,843 Frames, 1 Bank)':42s} | {'N':5s} | {'P224':6s} | {'P518':6s} | {'VCLoc':6s} | {'DS_AUC':6s} | {'DS_AP':6s} | {'EER':5s} | {'T0-5':5s} | {'<=1s':4s} | {'FA/1k':5s}")
print("-" * 124)

summary = []
saved_scores = {}
tot_f, tot_t2, tot_t5, tot_tvl = 0, 0.0, 0.0, 0.0
tot_ev, tot_t05, tot_w1s, tot_det, tot_ns, tot_fa = 0, 0, 0, 0, 0, 0
delays_f = []
bank_mb_list = []

for sc in scenes:
    sc_dir = os.path.join(DATA_ROOT, sc)
    tr_dirs, te_dirs = [], []
    for r, ds, fs in os.walk(sc_dir):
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

    tr_c2, tr_p2 = build_tr_feats(tr_paths, tf224, bs=64, need_cls=True)
    tr_p5 = build_tr_feats(tr_paths, tf518, bs=16, need_cls=False)

    f2 = tr_p2.reshape(-1, 384); f5 = tr_p5.reshape(-1, 384)
    b2_h = f2[rng.choice(len(f2), min(8192, len(f2)), replace=False)].to(device)
    b5_h = f5[rng.choice(len(f5), min(16384, len(f5)), replace=False)].to(device)
    tr_c2_h = tr_c2.to(device)
    tr_nb_h = build_vc_nb(tr_p2, rad=1)

    # 记忆库存储体积（fp16: b2 + b5 + tr_c2 + tr_p2）
    bank_bytes = (b2_h.numel() + b5_h.numel() + tr_c2.numel() + tr_p2.numel()) * 2
    bank_mb_list.append(bank_bytes / (1024**2))

    # 仅用 train/ 统计量定标准化与早检阈值（零测试泄漏）
    def tr_gstats(tr_pt, topk, cap):
        be, bo = tr_pt[0::2].reshape(-1, 384), tr_pt[1::2].reshape(-1, 384)
        be = be[rng.choice(len(be), min(cap, len(be)), replace=False)].to(device)
        bo = bo[rng.choice(len(bo), min(cap, len(bo)), replace=False)].to(device)
        r1, c1 = score_global_batch(tr_pt[0::2].to(device), bo, topk)
        r2, c2 = score_global_batch(tr_pt[1::2].to(device), be, topk)
        rr, cc = np.concatenate([r1, r2]), np.concatenate([c1, c2])
        return rr, cc, float(rr.mean()), float(max(rr.std(), 1e-4)), float(cc.mean()), float(max(cc.std(), 1e-4))

    _, tr_q2, mu_r2, sd_r2, mu_q2, sd_q2 = tr_gstats(tr_p2, 8, 4096)
    _, tr_q5, mu_r5, sd_r5, mu_q5, sd_q5 = tr_gstats(tr_p5, 16, 8192)
    tr_vl = score_vc_local_batch(tr_c2_h, tr_p2.to(device), tr_c2_h, tr_nb_h, kv=16, topk=8, leave_self=True)
    mu_vl, sd_vl = float(tr_vl.mean()), float(max(tr_vl.std(), 1e-4))

    n_m = min(len(tr_q2), len(tr_q5), len(tr_vl))
    tr_al = 0.4*((tr_q2[:n_m]-mu_q2)/sd_q2) + 0.4*((tr_q5[:n_m]-mu_q5)/sd_q5) + 0.2*((tr_vl[:n_m]-mu_vl)/sd_vl)
    thr_al = float(np.quantile(tr_al, 0.995))

    sc_y, l2, l5, lv, lds = [], [], [], [], []
    sev, st05, sw1s, sdet, sns, sfa = 0, 0, 0, 0, 0, 0

    for td in te_dirs:
        imgs = sorted([f for f in os.listdir(td) if f.lower().endswith((".jpg",".png",".jpeg"))], key=nat_key)
        gt = np.load(td + ".npy").astype(int)
        paths = [os.path.join(td, f) for f in imgs]
        r2, q2, r5, q5, vl, tg2, tg5, tgvl = run_video_stride1(paths, b2_h, b5_h, tr_c2_h, tr_nb_h)
        tot_t2 += tg2; tot_t5 += tg5; tot_tvl += tgvl

        zr2, zq2 = (r2-mu_r2)/sd_r2, (q2-mu_q2)/sd_q2
        zr5, zq5 = (r5-mu_r5)/sd_r5, (q5-mu_q5)/sd_q5
        zvl = (vl-mu_vl)/sd_vl

        z_ds = 0.375*zr2 + 0.375*zr5 + 0.25*zvl
        z_al = 0.40*zq2 + 0.40*zq5 + 0.20*zvl

        sc_y.append(gt); l2.append(zr2); l5.append(zr5); lv.append(zvl); lds.append(z_ds)
        vid_key = f"{sc.replace(' ','_')}__{os.path.relpath(td, sc_dir).replace('/','_')}"
        saved_scores[vid_key + "__y"] = gt.astype(np.uint8)
        saved_scores[vid_key + "__ds"] = z_ds.astype(np.float32)
        saved_scores[vid_key + "__al"] = z_al.astype(np.float32)

        # 逐帧早检（按 16 帧决策时钟评估，保证与论文早检口径一致: step=16, T0-5=80帧, <=1s=30帧）
        alarm_16 = (z_al[::16] >= thr_al)
        y_16 = gt[::16]
        nm = (y_16 == 0)
        sns += int(nm.sum()); sfa += int(alarm_16[nm].sum())
        in_ev, st_i, evs = False, 0, []
        for i, yv in enumerate(y_16):
            if yv == 1 and not in_ev: in_ev, st_i = True, i
            elif yv == 0 and in_ev: in_ev = False; evs.append((st_i, i - 1))
        if in_ev: evs.append((st_i, len(y_16) - 1))
        for a_i, b_i in evs:
            sev += 1; tot_ev += 1
            if a_i > 0 and alarm_16[a_i - 1]: continue
            hit = next((i for i in range(a_i, b_i + 1) if alarm_16[i]), None)
            if hit is not None:
                d = hit - a_i
                sdet += 1; tot_det += 1; delays_f.append(d * 16)
                if d <= 5: st05 += 1; tot_t05 += 1
                if d <= 1: sw1s += 1; tot_w1s += 1

    yy = np.concatenate(sc_y)
    tot_f += len(yy)
    a2 = roc_auc_score(yy, np.concatenate(l2))*100
    a5 = roc_auc_score(yy, np.concatenate(l5))*100
    av = roc_auc_score(yy, np.concatenate(lv))*100
    ads = roc_auc_score(yy, np.concatenate(lds))*100
    apds = average_precision_score(yy, np.concatenate(lds))*100
    eer = compute_eer(yy, np.concatenate(lds))
    tot_ns += sns; tot_fa += sfa
    fa_1k = sfa / max(1, sns) * 1000.0
    summary.append({
        "scene": sc, "frames": int(len(yy)), "P224": a2, "P518": a5, "VCLoc": av,
        "DS_VCPM_AUC": ads, "DS_VCPM_AP": apds, "EER": eer,
        "T0_5": f"{st05}/{sev}", "within_1s": sw1s, "FA_1k": fa_1k
    })
    print(f"{sc:42s} | {len(yy):5d} | {a2:5.2f}% | {a5:5.2f}% | {av:5.2f}% | {ads:5.2f}% | {apds:5.2f}% | {eer:4.1f}% | {st05:2d}/{sev:<2d} | {sw1s:4d} | {fa_1k:5.1f}", flush=True)

print("-" * 124)
m2 = np.mean([x["P224"] for x in summary])
m5 = np.mean([x["P518"] for x in summary])
mv = np.mean([x["VCLoc"] for x in summary])
mds = np.mean([x["DS_VCPM_AUC"] for x in summary])
mapds = np.mean([x["DS_VCPM_AP"] for x in summary])
meer = np.mean([x["EER"] for x in summary])
fa_tot = tot_fa / max(1, tot_ns) * 1000.0
md_sec = float(np.mean(delays_f)) / 30.0 if delays_f else float("nan")
print(f"{'MACRO-7 MEAN (100% ALL 35,843 FRAMES)':42s} | {tot_f:5d} | {m2:5.2f}% | {m5:5.2f}% | {mv:5.2f}% | {mds:5.2f}% | {mapds:5.2f}% | {meer:4.1f}% | {tot_t05:2d}/{tot_ev:<2d} | {tot_w1s:4d} | {fa_tot:5.1f}")

peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
tot_gpu = tot_t2 + tot_t5 + tot_tvl
print(f"\n=== EDGE EFFICIENCY & EARLY-ALERTING SUMMARY ===")
print(f"  Backbone Params : {n_params_m:.2f} M (DINOv2-Small, frozen)")
print(f"  Memory Bank Size: {np.mean(bank_mb_list):.1f} MB / scene (fp16)")
print(f"  Peak GPU VRAM   : {peak_mb:.0f} MB")
print(f"  GPU Compute FPS : P224={tot_f/tot_t2:.1f} FPS | P518={tot_f/tot_t5:.1f} FPS | DS-VCPM(Full)={tot_f/tot_gpu:.1f} FPS ({tot_gpu/tot_f*1000:.2f} ms/frame)")
print(f"  Early Alerting  : T0-5={tot_t05}/{tot_ev} ({tot_t05/tot_ev*100:.1f}%) | <=1s={tot_w1s}/{tot_ev} | Mean Delay={md_sec:.2f}s | FA/1k={fa_tot:.1f}")
print(f"  Total Wall Time : {(time.monotonic()-t_all)/60:.1f} min")

with open(os.path.join(OUT_DIR, "drone_anomaly_dsvcpm_stride1.json"), "w") as f:
    json.dump({"per_scene": summary, "macro7": {"P224": m2, "P518": m5, "VCLoc": mv, "DS_VCPM_AUC": mds, "DS_VCPM_AP": mapds, "EER": meer}, "fps_full": tot_f/tot_gpu, "peak_vram_mb": peak_mb, "bank_mb": float(np.mean(bank_mb_list))}, f, indent=2)
np.savez_compressed(os.path.join(OUT_DIR, "drone_anomaly_dsvcpm_stride1_scores.npz"), **saved_scores)
print(f"Saved final tables & scores -> {OUT_DIR}/")
