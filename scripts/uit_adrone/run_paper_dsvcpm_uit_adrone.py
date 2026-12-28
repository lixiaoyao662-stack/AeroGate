import os, glob, re, time, json
import cv2, numpy as np, torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

TEST_FRAMES = "/root/autodl-tmp/uav_work/UIT-ADrone/test/frames"
TEST_MASKS  = "/root/autodl-tmp/uav_work/UIT-ADrone/test/test_frame_mask"
BANK_PATH   = "outputs_paper_final/uit_adrone_dsvcpm_bank.pt"
OUT_DIR     = "outputs_paper_final/uit_adrone_cache"
os.makedirs(OUT_DIR, exist_ok=True)
nat_key = lambda s: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert device.type == "cuda", "请确认当前在 GPU 模式！"

print("[INIT] Loading DINOv2-Small + UIT-ADrone DS-VCPM bank...", flush=True)
dino = torch.hub.load(glob.glob(os.path.join(torch.hub.get_dir(), "*dinov2*"))[0], "dinov2_vits14", source="local").eval().to(device)
bank = torch.load(BANK_PATH, map_location="cpu")
b2_h    = bank["b2_h"].to(device)
b5_h    = bank["b5_h"].to(device)
tr_c2_h = bank["tr_c2_h"].to(device)
st      = bank["stats"]

# 预构建 VCLoc 3x3 邻域库（fp16 GPU）
with torch.inference_mode():
    tr_p2_h = bank["tr_p2_h"].to(device)
    M = tr_p2_h.shape[0]
    x = tr_p2_h.view(M, 16, 16, 384).permute(0, 3, 1, 2)
    x = F.pad(x, (1, 1, 1, 1), mode="replicate")
    tr_nb_h = x.unfold(2, 3, 1).unfold(3, 3, 1).permute(0, 2, 3, 4, 5, 1).reshape(M, 256, 9, 384).contiguous()
    del tr_p2_h, x
torch.cuda.empty_cache()

tf224 = T.Compose([T.Resize((224,224)), T.ToTensor(), T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])
tf518 = T.Compose([T.Resize((518,518)), T.ToTensor(), T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])

class DualImgDataset(Dataset):
    def __init__(self, paths):
        self.paths = paths
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, idx):
        bgr = cv2.imread(self.paths[idx])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else np.zeros((224,224,3), np.uint8)
        pil = Image.fromarray(rgb)
        return tf224(pil), tf518(pil)

@torch.inference_mode()
def score_global_batch(pt_h, bank_h, topk):
    sim = torch.matmul(pt_h, bank_h.T)
    dist = 1.0 - sim.max(dim=-1).values.float()
    tm = torch.topk(dist, k=topk, dim=-1).values.mean(dim=-1)
    q25 = torch.quantile(dist, 0.25, dim=-1)
    return tm.cpu().numpy(), (tm - q25).clamp(min=0.0).cpu().numpy()

@torch.inference_mode()
def score_vcloc_batch(te_c_h, te_p_h, kv=16, topk=8):
    B = te_c_h.shape[0]
    sim_v = torch.matmul(te_c_h, tr_c2_h.T).float()
    top_v = torch.topk(sim_v, k=min(kv, M), dim=-1).indices
    con = np.zeros(B, dtype=np.float32)
    for i in range(B):
        nb = tr_nb_h[top_v[i]].permute(1, 0, 2, 3).reshape(256, -1, 384)
        q  = te_p_h[i].view(256, 1, 384)
        dist = 1.0 - torch.bmm(q, nb.transpose(1, 2)).squeeze(1).max(dim=-1).values.float()
        tm = float(torch.topk(dist, k=topk).values.mean().item())
        con[i] = max(0.0, tm - float(torch.quantile(dist, 0.25).item()))
    return con

def compute_eer(y_true, y_score):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float(0.5 * (fpr[idx] + fnr[idx]) * 100.0)

vid_names = sorted([d for d in os.listdir(TEST_FRAMES) if os.path.isdir(os.path.join(TEST_FRAMES, d))], key=nat_key)
print(f"[RUN] Evaluating {len(vid_names)} UIT-ADrone test videos (100% ALL frames, strictly causal)...", flush=True)

torch.cuda.reset_peak_memory_stats()
t_all = time.monotonic()
tot_gpu_s, tot_frames = 0.0, 0
all_y, all_r2, all_r5, all_vl, all_ds, all_al = [], [], [], [], [], []
macro_v_aucs = []
per_vid_summary = []

for idx_v, vn in enumerate(vid_names, 1):
    cache_p = os.path.join(OUT_DIR, f"{vn}.npz")
    mask_p  = os.path.join(TEST_MASKS, f"{vn}.npy")
    if not os.path.exists(mask_p):
        print(f"  [{idx_v:2d}/{len(vid_names)}] SKIP (no mask): {vn}", flush=True)
        continue

    if os.path.exists(cache_p):
        z = np.load(cache_p)
        gt, zr2, zr5, zvl, z_ds, z_al = z["y"], z["r2"], z["r5"], z["vl"], z["ds"], z["al"]
        dt_str = "cached"
    else:
        t_v = time.monotonic()
        vdir = os.path.join(TEST_FRAMES, vn)
        imgs = sorted([f for f in os.listdir(vdir) if f.lower().endswith((".jpg",".png",".jpeg"))], key=nat_key)
        gt = np.load(mask_p).astype(np.uint8)
        L = min(len(imgs), len(gt))
        imgs = imgs[:L]; gt = gt[:L]
        paths = [os.path.join(vdir, f) for f in imgs]

        dl = DataLoader(DualImgDataset(paths), batch_size=32, shuffle=False, num_workers=8, pin_memory=True, prefetch_factor=2)
        r2_l, q2_l, r5_l, q5_l, vl_l = [], [], [], [], []
        for x2, x5 in dl:
            x2 = x2.to(device, non_blocking=True)
            x5 = x5.to(device, non_blocking=True)
            torch.cuda.synchronize(); tg0 = time.monotonic()
            with torch.inference_mode():
                d2 = dino.forward_features(x2)
                c2 = F.normalize(d2["x_norm_clstoken"], dim=-1).half()
                p2 = F.normalize(d2["x_norm_patchtokens"], dim=-1).half()
                rr2, qq2 = score_global_batch(p2, b2_h, topk=8)
                vv = score_vcloc_batch(c2, p2, kv=16, topk=8)

                p5 = F.normalize(dino.forward_features(x5)["x_norm_patchtokens"], dim=-1).half()
                rr5, qq5 = score_global_batch(p5, b5_h, topk=16)
            torch.cuda.synchronize(); tot_gpu_s += (time.monotonic() - tg0)
            r2_l.append(rr2); q2_l.append(qq2); r5_l.append(rr5); q5_l.append(qq5); vl_l.append(vv)

        r2, q2 = np.concatenate(r2_l), np.concatenate(q2_l)
        r5, q5 = np.concatenate(r5_l), np.concatenate(q5_l)
        vl     = np.concatenate(vl_l)

        zr2 = (r2 - st["mu_r2"]) / st["sd_r2"]
        zq2 = (q2 - st["mu_q2"]) / st["sd_q2"]
        zr5 = (r5 - st["mu_r5"]) / st["sd_r5"]
        zq5 = (q5 - st["mu_q5"]) / st["sd_q5"]
        zvl = (vl - st["mu_vl"]) / st["sd_vl"]

        # 与 Drone-Anomaly 100% 完全一致的 DS-VCPM 公式！
        z_ds = (0.375 * zr2 + 0.375 * zr5 + 0.25 * zvl).astype(np.float32)
        z_al = (0.40  * zq2 + 0.40  * zq5 + 0.20 * zvl).astype(np.float32)
        np.savez_compressed(cache_p, y=gt, r2=zr2.astype(np.float32), r5=zr5.astype(np.float32), vl=zvl.astype(np.float32), ds=z_ds, al=z_al)
        dt_str = f"{time.monotonic()-t_v:4.1f}s"

    tot_frames += len(gt)
    all_y.append(gt); all_r2.append(zr2); all_r5.append(zr5); all_vl.append(zvl); all_ds.append(z_ds); all_al.append(z_al)
    v_auc = roc_auc_score(gt, z_ds)*100 if (0 < gt.sum() < len(gt)) else float("nan")
    if not np.isnan(v_auc): macro_v_aucs.append(v_auc)
    per_vid_summary.append({"video": vn, "frames": int(len(gt)), "abn_frames": int(gt.sum()), "DS_AUC": None if np.isnan(v_auc) else round(v_auc, 2)})
    auc_str = f"{v_auc:5.2f}%" if not np.isnan(v_auc) else "  N/A "
    print(f"  [{idx_v:2d}/{len(vid_names)}] {vn:34s} | N={len(gt):5d} (abn={int(gt.sum()):4d}) | DS_AUC={auc_str} | {dt_str}", flush=True)

yy  = np.concatenate(all_y)
sr2 = np.concatenate(all_r2); sr5 = np.concatenate(all_r5); svl = np.concatenate(all_vl)
sds = np.concatenate(all_ds); sal = np.concatenate(all_al)

auc_r2 = roc_auc_score(yy, sr2)*100
auc_r5 = roc_auc_score(yy, sr5)*100
auc_vl = roc_auc_score(yy, svl)*100
auc_ds = roc_auc_score(yy, sds)*100
ap_ds  = average_precision_score(yy, sds)*100
eer_ds = compute_eer(yy, sds)
auc_al = roc_auc_score(yy, sal)*100
ap_al  = average_precision_score(yy, sal)*100
macro_v = float(np.mean(macro_v_aucs))

print("\n================ UIT-ADRONE 100% ALL-FRAME STRICTLY CAUSAL RESULTS ================")
print(f"  Total Evaluated : {len(per_vid_summary)} videos | {len(yy):,} frames (abn={int(yy.sum()):,}, {yy.mean()*100:.2f}%)")
print(f"  P224  Micro AUC : {auc_r2:6.2f}%")
print(f"  P518  Micro AUC : {auc_r5:6.2f}%")
print(f"  VCLoc Micro AUC : {auc_vl:6.2f}%")
print(f"  DS-VCPM (Full)  : Micro AUROC = {auc_ds:6.2f}% | AP = {ap_ds:5.2f}% | EER = {eer_ds:4.1f}% | Macro-Video AUROC = {macro_v:6.2f}%")
print(f"  DS-VCPM (Q25)   : Micro AUROC = {auc_al:6.2f}% | AP = {ap_al:5.2f}%")

# 严格低误报档位早检统计（按 UIT-ADrone 提取帧率 ~6fps: T0-5 对应前 16 帧 ~2.7s, <=1s 对应前 6 帧）
print("\n=== UIT-ADRONE EARLY-ALERTING OPERATING TABLE (DS_Q25 vs DS_Raw, Strictly Causal) ===")
for name, arr_list in (("DS_Raw", all_ds), ("DS_Q25", all_al)):
    all_norm = np.concatenate([s[y == 0] for y, s in zip(all_y, arr_list)])
    print(f"  -- {name} --")
    for target_fa in (5.0, 10.0, 20.0, 30.0):
        thr = float(np.quantile(all_norm, 1.0 - target_fa / 1000.0))
        ns, fa, tot_ev, t05, w1s, det, delays = 0, 0, 0, 0, 0, 0, []
        for y, s in zip(all_y, arr_list):
            al = (s >= thr)
            ns += int((y == 0).sum()); fa += int(al[y == 0].sum())
            in_ev, st_i, evs = False, 0, []
            for i, yv in enumerate(y):
                if yv == 1 and not in_ev: in_ev, st_i = True, i
                elif yv == 0 and in_ev: in_ev = False; evs.append((st_i, i - 1))
            if in_ev: evs.append((st_i, len(y) - 1))
            for a_i, b_i in evs:
                tot_ev += 1
                if a_i > 0 and al[a_i - 1]: continue
                hi = next((i for i in range(a_i, b_i + 1) if al[i]), None)
                if hi is not None:
                    dd = hi - a_i; det += 1; delays.append(dd)
                    if dd <= 16: t05 += 1
                    if dd <= 6:  w1s += 1
        md = float(np.mean(delays)) if delays else float("nan")
        print(f"    FA<={target_fa:4.1f}/1k (act={fa/max(1,ns)*1000:5.2f}) | T0-5(<=16f): {t05:3d}/{tot_ev} ({t05/max(1,tot_ev)*100:4.1f}%) | <=1s(<=6f): {w1s:3d}/{tot_ev} | Det: {det:3d}/{tot_ev} | MeanDelay={md:5.1f}f")

peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
if tot_gpu_s > 0:
    print(f"\n  GPU Compute FPS : {tot_frames/tot_gpu_s:.1f} FPS | Peak VRAM: {peak_mb:.0f} MB | Wall: {(time.monotonic()-t_all)/60:.1f} min")

out_json = "outputs_paper_final/uit_adrone_dsvcpm_stride1.json"
with open(out_json, "w") as f:
    json.dump({
        "micro_P224": auc_r2, "micro_P518": auc_r5, "micro_VCLoc": auc_vl,
        "micro_DS_AUROC": auc_ds, "micro_DS_AP": ap_ds, "micro_DS_EER": eer_ds,
        "macro_video_DS_AUROC": macro_v, "micro_Q25_AUROC": auc_al, "micro_Q25_AP": ap_al,
        "total_frames": int(len(yy)), "n_videos": len(per_vid_summary),
        "per_video": per_vid_summary
    }, f, indent=2)
print(f"Saved UIT-ADrone final results -> {out_json}")
