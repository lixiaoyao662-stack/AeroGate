import os, glob, re, time
import cv2, numpy as np, torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import roc_auc_score

TEST_FRAMES = "/root/autodl-tmp/uav_work/UIT-ADrone/test/frames"
BANK_PATH   = "outputs_paper_final/uit_adrone_dsvcpm_bank.pt"
CACHE_DIR   = "outputs_paper_final/uit_adrone_cache"
AUDIT_NPZ   = "outputs_paper_final/audit/uit_adrone_vram_full_stride1.npz"
OUT_NPZ     = "outputs_paper_final/audit/uit_strict_single_var_direct_q25.npz"
nat_key = lambda s: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

def sig(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

def causal_jump(s, beta=0.05, clip_hi=2.0):
    out = np.zeros_like(s, dtype=np.float32)
    mu = 0.0
    for t in range(len(s)):
        d = float(s[t]) - mu
        out[t] = d
        mu = mu + beta * min(d, clip_hi)
    return out

def eval_alert_stream(scores_by_vid, y_by_vid, budgets=(5, 10, 20), mode="protB"):
    # scores_by_vid: list of 1D arrays (51 videos), y_by_vid: list of 1D int arrays
    n_vids = len(scores_by_vid)
    # 5-fold contiguous/round-robin video split matching uit_5fold_frozen_thr_calibration
    folds = [list(range(f, n_vids, 5)) for f in range(5)]
    res = {}
    for B in budgets:
        if mode == "protB":
            norm_all = np.concatenate([sc[y == 0] for sc, y in zip(scores_by_vid, y_by_vid)])
            u = np.sort(norm_all)[::-1]
            m = int(B * len(u) // 1000)
            thrs = [float(u[m])] * n_vids
        else:
            thrs = [0.0] * n_vids
            for f_idx in range(5):
                val_set = set(folds[f_idx])
                cal_norm = np.concatenate([scores_by_vid[i][y_by_vid[i] == 0] for i in range(n_vids) if i not in val_set])
                u = np.sort(cal_norm)[::-1]
                m = int(B * len(u) // 1000)
                t_val = float(u[m])
                for i in val_set:
                    thrs[i] = t_val

        n_norm, fp_dec, fp_ep = 0, 0, 0
        ev_det, ev_nt, ev_r1, ev_t = [], [], [], []
        ev_mid, ev_vid = [], []
        for vi, (sc, y) in enumerate(zip(scores_by_vid, y_by_vid)):
            al = (sc > thrs[vi]).astype(np.int32)
            n_norm += int((y == 0).sum())
            fp_dec += int(((al == 1) & (y == 0)).sum())
            prev = 0
            for t in range(len(y)):
                if al[t] == 1 and prev == 0 and y[t] == 0:
                    fp_ep += 1
                prev = al[t]
            # contiguous events
            in_ev = False; st = 0
            for t in range(len(y) + 1):
                cur = int(y[t]) if t < len(y) else 0
                if cur == 1 and not in_ev:
                    in_ev = True; st = t
                elif cur == 0 and in_ev:
                    in_ev = False; ed = t
                    seg = al[st:ed]
                    hits = np.where(seg == 1)[0]
                    det = int(len(hits) > 0)
                    # strict rising edge inside event
                    nt = 0
                    for k in range(st, ed):
                        if al[k] == 1 and (k == 0 or al[k-1] == 0):
                            nt = 1; break
                    lat = float(hits[0]) / 6.0 if det else np.nan
                    r1 = int(det and lat <= 1.0 + 1e-9)
                    ev_det.append(det); ev_nt.append(nt); ev_r1.append(r1); ev_t.append(lat)
                    ev_mid.append(int(st > 0)); ev_vid.append(vi)
        res[B] = {
            "obs_fa": 1000.0 * fp_dec / n_norm, "fp_ep": fp_ep,
            "det": np.array(ev_det), "nt": np.array(ev_nt), "r1": np.array(ev_r1),
            "lat": np.array(ev_t), "mid": np.array(ev_mid), "vid": np.array(ev_vid),
        }
    return res

def boot_diff_ci(a_arr, b_arr, vid_arr, n_boot=20000, seed=42):
    rng = np.random.default_rng(seed)
    n_vids = int(vid_arr.max()) + 1
    # per-video counts of (b - a) and n_events
    diffs = np.zeros(n_vids); cnts = np.zeros(n_vids)
    for v in range(n_vids):
        m = (vid_arr == v)
        diffs[v] = (b_arr[m] - a_arr[m]).sum()
        cnts[v] = m.sum()
    idx = rng.integers(0, n_vids, size=(n_boot, n_vids))
    rates = 100.0 * diffs[idx].sum(axis=1) / np.maximum(cnts[idx].sum(axis=1), 1.0)
    return float(100.0 * (b_arr.sum() - a_arr.sum()) / len(a_arr)), float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))

def report_pair(label, g_list, s_list, y_list):
    a1_list, a8_list = [], []
    for g, s in zip(g_list, s_list):
        a1_list.append(causal_jump(0.7 * g + 0.3 * s))
        a8_list.append(np.maximum(causal_jump(g), causal_jump(s)))
    for mode in ("protB", "protACV"):
        r1 = eval_alert_stream(a1_list, y_list, mode=mode)
        r8 = eval_alert_stream(a8_list, y_list, mode=mode)
        print(f"\n=== {label} | {mode} ===")
        for B in (5, 10, 20):
            x1, x8 = r1[B], r8[B]
            mid = x1["mid"] == 1
            m5_1 = ((x1["det"] == 1) & (x1["lat"] <= 5.0 + 1e-9))[mid].astype(int)
            m5_8 = ((x8["det"] == 1) & (x8["lat"] <= 5.0 + 1e-9))[mid].astype(int)
            d_pt, d_lo, d_hi = boot_diff_ci(x1["det"], x8["det"], x1["vid"])
            md_pt, md_lo, md_hi = boot_diff_ci(x1["det"][mid], x8["det"][mid], x1["vid"][mid])
            m5_pt, m5_lo, m5_hi = boot_diff_ci(m5_1, m5_8, x1["vid"][mid])
            joint = (x1["det"] == 1) & (x8["det"] == 1)
            dt = x8["lat"][joint] - x1["lat"][joint]
            ea, ti, la = int((dt < -1e-6).sum()), int((np.abs(dt) <= 1e-6).sum()), int((dt > 1e-6).sum())
            med = float(np.median(dt)) if joint.sum() > 0 else np.nan
            print(f"  B={B:2d} | FA={x1['obs_fa']:5.2f}/{x8['obs_fa']:5.2f} | Ep={x1['fp_ep']:4d}/{x8['fp_ep']:4d} | "
                  f"Det={x1['det'].sum():3d}({x1['nt'].sum():3d})->{x8['det'].sum():3d}({x8['nt'].sum():3d}) "
                  f"[{d_pt:+.2f}pp {d_lo:+.2f},{d_hi:+.2f}] | "
                  f"mDet={x1['det'][mid].sum():3d}->{x8['det'][mid].sum():3d} [{md_pt:+.2f}pp {md_lo:+.2f},{md_hi:+.2f}] | "
                  f"mR5={m5_1.sum():3d}->{m5_8.sum():3d} [{m5_pt:+.2f}pp {m5_lo:+.2f},{m5_hi:+.2f}] | "
                  f"J={int(joint.sum())}: {ea}/{ti}/{la} med={med:.3f}s")

# 1. Load archived bank, cache, and audit arrays & VERIFY 100% EXACT MATCH
bank = torch.load(BANK_PATH, map_location="cpu")
st = bank["stats"]
aud = np.load(AUDIT_NPZ)
r_onl_all, stu_m_all, stu_q_all, y_aud_all = aud["r_onl"], aud["stu_m"], aud["stu_q"], aud["y"].astype(int)

vid_names = sorted([d for d in os.listdir(TEST_FRAMES) if os.path.isdir(os.path.join(TEST_FRAMES, d))], key=nat_key)
y_list, z_v_list, w_list, ag_approx_list, stu_q_list, vid_lens = [], [], [], [], [], []
r2_list, r5_list, gate_list, aero_list = [], [], [], []
ptr = 0
for vn in vid_names:
    z = np.load(os.path.join(CACHE_DIR, f"{vn}.npz"))
    L = len(z["y"])
    yv = z["y"].astype(int)
    assert np.array_equal(yv, y_aud_all[ptr:ptr+L]), f"Label mismatch at {vn}"
    rv = r_onl_all[ptr:ptr+L]
    wv = 0.45 * sig((rv - 0.78) / 0.03)
    # Check whether r2/r5/vl in cache are raw or standardized
    r2v, r5v, vlv, dsv, alv = z["r2"].astype(np.float32), z["r5"].astype(np.float32), z["vl"].astype(np.float32), z["ds"].astype(np.float32), z["al"].astype(np.float32)
    z2 = (r2v - st["mu_r2"]) / (st["sd_r2"] + 1e-6)
    z5 = (r5v - st["mu_r5"]) / (st["sd_r5"] + 1e-6)
    zv = (vlv - st["mu_vl"]) / (st["sd_vl"] + 1e-6)
    zm = 0.5 * (z2 + z5)
    zg = (1.0 - wv) * zm + wv * zv
    ag_approx = alv + (zg - dsv)
    sm = stu_m_all[ptr:ptr+L].astype(np.float32)
    sq = stu_q_all[ptr:ptr+L].astype(np.float32)
    y_list.append(yv); z_v_list.append(zv); w_list.append(wv)
    ag_approx_list.append(ag_approx); stu_q_list.append(sq)
    r2_list.append(r2v); r5_list.append(r5v)
    gate_list.append(zg); aero_list.append(0.7 * zg + 0.3 * sm)
    vid_lens.append(L); ptr += L

assert ptr == len(y_aud_all)
auc_gm = 100.0 * roc_auc_score(np.concatenate(y_list), np.concatenate(gate_list))
auc_ag = 100.0 * roc_auc_score(np.concatenate(y_list), np.concatenate(aero_list))
print(f"[SANITY CHECK ARCHIVED] Frames={ptr} | GatedMem={auc_gm:.2f}% (expect 68.44%) | AeroGate={auc_ag:.2f}% (expect 71.78%)")
report_pair("ARCHIVED APPROX (BASELINE CHECK)", ag_approx_list, stu_q_list, y_list)

# 2. Stream 51 test videos through frozen DINOv2-S/14 against EXACT archived b2_h and b5_h
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
dino = torch.hub.load(glob.glob(os.path.join(torch.hub.get_dir(), "*dinov2*"))[0], "dinov2_vits14", source="local").eval().to(device)
b2_t = bank["b2_h"].to(device).half().T.contiguous()  # [384, 16384]
b5_t = bank["b5_h"].to(device).half().T.contiguous()  # [384, 32768]

tf224 = T.Compose([T.Resize((224,224)), T.ToTensor(), T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])
tf518 = T.Compose([T.Resize((518,518)), T.ToTensor(), T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])

class DualDS(Dataset):
    def __init__(self, paths): self.paths = paths
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        bgr = cv2.imread(self.paths[i])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else np.zeros((224,224,3), np.uint8)
        im = Image.fromarray(rgb)
        return tf224(im), tf518(im)

t0 = time.monotonic()
ag_direct_list = []
q2_all, q5_all = [], []
max_r2_err, max_r5_err = 0.0, 0.0

with torch.inference_mode():
    for vi, vn in enumerate(vid_names):
        vdir = os.path.join(TEST_FRAMES, vn)
        imgs = sorted([f for f in os.listdir(vdir) if f.lower().endswith((".jpg",".png",".jpeg"))], key=nat_key)
        L = vid_lens[vi]
        paths = [os.path.join(vdir, f) for f in imgs[:L]]
        dl = DataLoader(DualDS(paths), batch_size=64, shuffle=False, num_workers=8, pin_memory=True)
        r2_out, q2_out, r5_out, q5_out = [], [], [], []
        for x2, x5 in dl:
            x2 = x2.to(device, non_blocking=True); x5 = x5.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(dtype=torch.float16):
                p2 = F.normalize(dino.forward_features(x2)["x_norm_patchtokens"], dim=-1).half()
                d2 = 1.0 - torch.matmul(p2, b2_t).max(dim=-1).values.float()
                p5 = F.normalize(dino.forward_features(x5)["x_norm_patchtokens"], dim=-1).half()
                # chunked matmul for 518 to stay lean on VRAM
                d5_list = []
                for k in range(0, p5.shape[0], 16):
                    d5_list.append(1.0 - torch.matmul(p5[k:k+16], b5_t).max(dim=-1).values.float())
                d5 = torch.cat(d5_list, dim=0)
            tm2 = torch.topk(d2, k=8, dim=-1).values.mean(dim=-1)
            qq2 = (tm2 - torch.quantile(d2, 0.25, dim=-1)).clamp(min=0.0)
            tm5 = torch.topk(d5, k=24, dim=-1).values.mean(dim=-1)
            qq5 = (tm5 - torch.quantile(d5, 0.25, dim=-1)).clamp(min=0.0)
            r2_out.append(tm2.cpu().numpy()); q2_out.append(qq2.cpu().numpy())
            r5_out.append(tm5.cpu().numpy()); q5_out.append(qq5.cpu().numpy())
        r2_c = np.concatenate(r2_out); q2_c = np.concatenate(q2_out)
        r5_c = np.concatenate(r5_out); q5_c = np.concatenate(q5_out)
        max_r2_err = max(max_r2_err, float(np.max(np.abs(r2_c - r2_list[vi]))))
        max_r5_err = max(max_r5_err, float(np.max(np.abs(r5_c - r5_list[vi]))))
        zq2 = (q2_c - st["mu_q2"]) / (st["sd_q2"] + 1e-6)
        zq5 = (q5_c - st["mu_q5"]) / (st["sd_q5"] + 1e-6)
        am_dir = 0.5 * (zq2 + zq5)
        ag_dir = (1.0 - w_list[vi]) * am_dir + w_list[vi] * z_v_list[vi]
        ag_direct_list.append(ag_dir.astype(np.float32))
        q2_all.append(q2_c.astype(np.float32)); q5_all.append(q5_c.astype(np.float32))
        if (vi + 1) % 10 == 0 or vi == len(vid_names) - 1:
            print(f"  [{vi+1:2d}/51] {vn:32s} | elapsed={time.monotonic()-t0:.0f}s | max_r2_err={max_r2_err:.4f} max_r5_err={max_r5_err:.4f}", flush=True)

np.savez_compressed(OUT_NPZ, q2=np.concatenate(q2_all), q5=np.concatenate(q5_all), ag_dir=np.concatenate(ag_direct_list))
print(f"\n[BIT-LEVEL BANK VERIFICATION] max_r2_err={max_r2_err:.5f}, max_r5_err={max_r5_err:.5f}")
report_pair("STRICT SINGLE-VARIABLE DIRECT Q25 (EXACT ARCHIVED BANK + EXACT ARCHIVED STUDENT)", ag_direct_list, stu_q_list, y_list)
