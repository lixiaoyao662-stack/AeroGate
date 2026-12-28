# AeroGate: Viewpoint-Adaptive Spatial Memory and Decoupled Alerting for Online Aerial Video Anomaly Detection

Official code and evaluation scripts for **AeroGate**, a causal framework for online aerial video anomaly detection.

**Authors:** Hejin Wang, Lixian Yan, and Shifeng Li\*  
School of Computer Science and Artificial Intelligence, Bohai University, Jinzhou, 121013, China  
\*Corresponding author: `limax_2008@outlook.com`

---

## Overview

<p align="center">
  <img src="assets/aerogate_architecture.png" alt="AeroGate Architecture" width="100%">
</p>

In aerial video anomaly detection, spatial correspondence can either expose ordinary objects in unusual locations (e.g., a vehicle entering a pedestrian zone) or fail under camera motion (e.g., shifting background patches during railway inspection). **AeroGate** addresses this trade-off with two core mechanisms built on a frozen DINOv2 encoder:

1. **Viewpoint-Adaptive Spatial Memory**: Uses the upper tail of patch-matching distances to detect localized anomalies and the ratio of median distances under restricted ($3\times 3$) vs. unrestricted searches over shared normal views to estimate spatial reliability at every frame, dynamically governing global-local memory fusion alongside a lightweight spatial reconstruction branch.
2. **Decoupled Causal Alerting (Dual-Max)**: Separates frame ranking from online alerting by tracking the memory and reconstruction branches against independent clipped-EMA causal baselines and triggering on the larger branch response.

---

## Main Results

| Benchmark | Metric | AeroGate (ViT-S/14) | AeroGate (ViT-B/14) |
| :--- | :--- | :---: | :---: |
| **Drone-Anomaly** (7 scenes) | Mean Frame AUROC | **85.09%** | 84.35% |
| **Drone-Anomaly** (7 scenes) | Mean AP / EER | 66.94% / 20.8% | — |
| **UIT-ADrone** (147,005 frames) | Pooled Frame AUROC | **71.78%** | 71.60% |
| **UIT-ADrone** (44 mixed videos) | Mean Per-Video AUROC | **57.69%** | 60.06% |
| **Efficiency** (RTX 4080 SUPER) | Frame-Scoring Throughput | **58.2 FPS** (1,515 MiB) | 26.2 FPS (4,126 MiB) |

### Online Event Alerting (UIT-ADrone, Protocol B, 10 FA/1k)

| Alert Rule | Detected Events (of 629) | Mid-Video $\le$ 5 s (of 606) | False-Alarm Episodes |
| :--- | :---: | :---: | :---: |
| AeroGate (Linear) | 76 | 38 | 408 |
| **AeroGate (Dual-Max)** | **125** (+7.79 pp) | **56** | 508 |

---

## Repository Structure

```text
AeroGate/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── assets/
│   └── aerogate_architecture.png               # Framework overview diagram
└── scripts/
    ├── drone_anomaly/
    │   ├── run_paper_dsvcpm_stride1.py         # Multiscale global/local memory + spatial reconstruction
    │   ├── run_vram_gate_stride1_drone.py      # Adaptive spatial reliability gate & Dual-Max alerting
    │   ├── run_p1_pure_spatial_isolation.py    # Controlled single-scale (224px) spatial search isolation
    │   ├── run_stage2_drone_protA_fixed.py     # Protocol A (official normal-train frozen thresholds)
    │   └── run_optionB1_vitb_oos_drone.py      # DINOv2 ViT-B/14 cross-scale evaluation
    ├── uit_adrone/
    │   ├── build_uit_dsvcpm_bank.py            # Normal memory bank construction on UIT-ADrone
    │   ├── run_paper_dsvcpm_uit_adrone.py      # Frame-level scoring & student reconstruction
    │   ├── run_uit_vram_gate_and_6fps_audit.py # Adaptive gate, Dual-Max alerting & Protocol B
    │   ├── run_stage2_uit_cv_calibration.py    # Protocol A-CV (5-fold cross-video calibration)
    │   ├── run_optionB2_B3_uit_gpu.py          # Protocol A (33/8 train split) & ViT-B/14 evaluation
    │   ├── run_strict_single_var_q25_uit.py    # Strict single-variable direct Q25 contrast control
    │   └── run_uit_41vid_direct_q25_control.py # Rebuilt 41-video + 2-fold OOS standardization control
    └── ablations_and_eval/
        ├── run_stage1_revision.py              # 13-point lambda_S sweep, gate sensitivity, 2x2x2 A1-A8
        ├── run_optionB_cpu_stats.py            # Paired first-alert timing & 20,000x video bootstrap CIs
        ├── run_p1_student_seeds_and_samples.py # Seed repeatability & training-sample sensitivity
        ├── run_final_frozen_thr_and_real_bench.py # Frozen-threshold verification & benchmark runner
        ├── bench_final_efficiency.py           # Frame-scoring latency, throughput & peak VRAM benchmark
        ├── sweep_gamma_sensitivity.py          # Alert branch-scale (gamma) sensitivity
        └── verify_exact_paper_dualmax.py       # Dual-Max alert rule verification
```

---

## Installation

```bash
conda create -n aerogate python=3.10 -y
conda activate aerogate
pip install -r requirements.txt
```

Pretrained DINOv2 weights (`dinov2_vits14` and `dinov2_vitb14`) are loaded automatically via `torch.hub` (`facebookresearch/dinov2`).

---

## Datasets

Both benchmarks are publicly available from their original authors:

- **Drone-Anomaly**: Jin et al., *"Anomaly Detection in Aerial Videos with Transformers"*, IEEE TGRS 2022.
- **UIT-ADrone**: Tran et al., *"UIT-ADrone: A Novel Drone Dataset for Traffic Anomaly Detection"*, IEEE JSTARS 2023.

Please download the datasets from their official sources and update the dataset root paths at the top of the scripts in `scripts/drone_anomaly/` and `scripts/uit_adrone/` to match your local directory layout.

---

## Reproducing Key Experiments

Run scripts from the repository root (after updating local dataset/output paths):

```bash
# 1. Drone-Anomaly main scoring, adaptive gating, and controlled spatial isolation
python scripts/drone_anomaly/run_paper_dsvcpm_stride1.py
python scripts/drone_anomaly/run_vram_gate_stride1_drone.py
python scripts/drone_anomaly/run_p1_pure_spatial_isolation.py
python scripts/drone_anomaly/run_stage2_drone_protA_fixed.py

# 2. UIT-ADrone memory bank, scoring, alerting, and calibration controls
python scripts/uit_adrone/build_uit_dsvcpm_bank.py
python scripts/uit_adrone/run_paper_dsvcpm_uit_adrone.py
python scripts/uit_adrone/run_uit_vram_gate_and_6fps_audit.py
python scripts/uit_adrone/run_stage2_uit_cv_calibration.py
python scripts/uit_adrone/run_optionB2_B3_uit_gpu.py

# 3. Hyperparameter sensitivity, 2x2x2 factorial ablation (A1-A8), and efficiency
python scripts/ablations_and_eval/run_stage1_revision.py
python scripts/ablations_and_eval/bench_final_efficiency.py
```

---

## License

This project is released under the [MIT License](LICENSE).
