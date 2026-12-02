# Industrial Anomaly Detection on MVTec AD (PyTorch)

Unsupervised industrial defect detection built from scratch in PyTorch. Models are trained **exclusively on defect-free (normal) images**. At test time, each system:
1. Classifies an image as **Normal** or **Defective** using a decision threshold selected solely on held-out normal validation images.
2. Localizes defects with a **pixel-level anomaly heatmap**.

---

## Architecture Diagram

```mermaid
flowchart LR
    subgraph Training["Training (Normal Images Only)"]
        A[Good Images] --> B[Resize 256x256 + ImageNet Norm\nCategory-Aware Augmentation]
        B --> C{Model}
        C -->|AE| D[ConvAutoencoder\nMSE Reconstruction Loss]
        C -->|RD4AD| E[Frozen WRN50 Teacher\nBottleneck + Student Cosine Loss]
        C -->|PatchCore Ref| F[Frozen WRN50 Layer 2+3\n10% Coreset Memory Bank]
        D --> G[checkpoints/<model>/<cat>/best.pt]
        E --> G
        F --> G
    end

    subgraph Validation["Validation (Normal Only)"]
        G --> H[Val Anomaly Scores]
        H --> I[95th-Percentile Threshold\nSaved in best.pt]
    end

    subgraph Testing["Testing & Evaluation"]
        J[Test Good + Defective] --> K[Anomaly Map + Gaussian Smoothing]
        K --> L[Image Score: max / top-k mean]
        L --> M[Image AUROC, Pixel AUROC, PRO, F1]
        K --> N[Side-by-Side Heatmaps + ROC]
    end

    subgraph Serving["Gradio Demo (app.py)"]
        O[Uploaded Image] --> P[src/inference/predictor.py]
        P --> Q[Score + Verdict + Heatmap Overlay]
    end
```

---

## Project Structure

```
mvtec-anomaly-detection/
├── README.md                  # Problem, architecture, real results, usage
├── requirements.txt           # Pinned CUDA-compatible dependencies
├── .gitignore                 # Ignores data/, checkpoints/, results/, venv/
├── app.py                     # Gradio demo (reuses src/inference/predictor.py)
├── configs/
│   └── default.yaml           # All hyperparameters (no magic numbers in code)
├── data/mvtec_ad/             # MVTec AD dataset (not committed)
├── src/
│   ├── __init__.py
│   ├── config.py              # YAML loader and validator
│   ├── utils/                 # seed.py, device.py, logger.py
│   ├── data/                  # dataset.py, transforms.py, splits.py
│   ├── models/                # autoencoder.py, rd4ad.py, patchcore.py
│   ├── training/              # trainer.py, losses.py, early_stopping.py
│   ├── inference/             # anomaly_map.py, predictor.py
│   ├── evaluation/            # metrics.py, thresholds.py, evaluate.py
│   └── visualization/         # plots.py, heatmaps.py
├── scripts/
│   ├── check_hardware.py      # Phase 0 hardware & GPU/VRAM plan report
│   ├── verify_data.py         # Dataset integrity & counts
│   ├── train.py               # CLI: --model ae|rd4ad|patchcore --category X
│   ├── evaluate.py            # CLI: evaluates checkpoints, saves metrics & plots
│   └── run_all.py             # Loops models x categories + comparison visuals
├── notebooks/
│   └── notebook.ipynb         # Thin display notebook importing from src/
├── tests/
│   ├── test_dataset.py        # Splits, shapes, zero overlap, good-only train
│   ├── test_models.py         # AE, RD4AD, and PatchCore forward shapes
│   └── test_metrics.py        # AUROC, PRO, threshold metrics, oracle F1
├── checkpoints/<model>/<category>/best.pt
└── results/
    ├── metrics.csv
    ├── plots/
    ├── heatmaps/
    └── logs/
```

---

## Dataset & Hardware Plan

- **Hardware used:** Windows 11, **NVIDIA GeForce RTX 2050 (4.0 GB VRAM)**, CUDA `12.6`, PyTorch `2.14.1+cu126`, 12 CPU cores.
- **Phase 0 Plan (`GPU < 6 GB VRAM`):** 5 MVTec AD categories at **256×256**, `batch_size=8`, `use_amp=true`, `num_workers=0`, 85%/15% deterministic train/val split (`seed=42`).
- **Category-aware augmentation:** Horizontal/vertical flips enabled **only** for textures (`carpet`), disabled on orientation-sensitive objects (`bottle`, `hazelnut`, `screw`, `transistor`).

| Category | Type | Train (`good`, 85%/15% split) | Test Normal | Test Defective | GT Masks | Defect Types |
|---|---|---:|---:|---:|---:|---|
| `bottle` | Object | 209 (178 / 31) | 20 | 63 | 63 | `broken_large(20)`, `broken_small(22)`, `contamination(21)` |
| `carpet` | Texture | 280 (238 / 42) | 28 | 89 | 89 | `color(19)`, `cut(17)`, `hole(17)`, `metal_contamination(17)`, `thread(19)` |
| `hazelnut` | Object | 391 (332 / 59) | 40 | 70 | 70 | `crack(18)`, `cut(17)`, `hole(18)`, `print(17)` |
| `screw` | Object | 320 (272 / 48) | 41 | 119 | 119 | `manipulated_front(24)`, `scratch_head(24)`, `scratch_neck(25)`, `thread_side(23)`, `thread_top(23)` |
| `transistor` | Object | 213 (182 / 31) | 60 | 40 | 40 | `bent_lead(10)`, `cut_lead(10)`, `damaged_case(10)`, `misplaced(10)` |

---

## Methods

1. **Convolutional Autoencoder (`ae`, trained from scratch):**
   - 5-block encoder (`3→32→64→128→256→256`, `Conv2d(k=4, s=2, p=1) → BN → LeakyReLU`), `1×1` bottleneck (`128` channels), mirrored `ConvTranspose2d` decoder, linear output.
   - Trained for 100 epochs with MSE loss (`Adam`, `lr=2e-4`). Anomaly map = Gaussian-smoothed (`σ=4.0`) channel-mean squared reconstruction error.
2. **Reverse Distillation (`rd4ad`, target ≥ 90% AUROC):**
   - Frozen ImageNet-pretrained `wide_resnet50_2` teacher (`eval` mode) feeding `layer1`, `layer2`, `layer3` into a trainable `OneClassBottleneck` + reversed `StudentDecoder`.
   - Trained with multi-scale `1 - cosine_similarity` loss (`Adam`, `lr=5e-3`, `betas=(0.5, 0.999)`): `200` epochs on `bottle`, `120` epochs on the remaining 4 categories.
3. **PatchCore (`patchcore`, Non-Trained Reference Benchmark):**
   - No gradient training. Extracts locally `3×3`-pooled `wide_resnet50_2` (`layer2 + layer3`) features, builds a `10%` greedy coreset memory bank, and scores via nearest-neighbor distance (`num_neighbors=9`).

---

## Results (`results/metrics.csv`)

### Per-Model Mean Across All 5 Categories

| Model | Trained? | Mean Img AUROC | Mean Img AUROC (top-K) | Mean Pixel AUROC | Mean PRO | Val-Thresh Acc | Val-Thresh F1 | Oracle F1 *(Upper Bound)* | Speed (ms/img) | Size (MB) | Total Train / Fit Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AE** | Yes (100 ep) | 79.88% | 80.35% | 87.85% | 73.10% | 67.59% | 65.62% | 84.35% | **7.28** | **13.54** | 87.45 min |
| **RD4AD** | Yes (120–200 ep) | **96.64%** | **96.92%** | **95.58%** | **89.08%** | **89.69%** | **91.11%** | **94.68%** | 21.74 | 183.60 | 237.73 min |
| **PatchCore** *(Ref)* | No (Coreset) | 98.82% | 99.05% | 98.64% | 93.41% | 93.93% | 95.66% | 97.93% | 108.66 | 407.13 | 11.35 min |

> **Targets:** RD4AD exceeded both targets on the first full pass — **96.64% mean Image AUROC** (target `≥ 90%`) and **95.58% mean Pixel AUROC** (target `≥ 90%`).

### Per-Category Breakdown

| Model | Category | Img AUROC | Pixel AUROC | PRO | Acc (Val) | Prec (Val) | Rec (Val) | F1 (Val) | Oracle F1 | Speed (ms/img) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ae` | `bottle` | 0.9373 | 0.8564 | 0.6857 | 0.7711 | 1.0000 | 0.6984 | 0.8224 | 0.9280 | 3.71 |
| `ae` | `carpet` | 0.6003 | 0.8140 | 0.5743 | 0.5641 | 0.8167 | 0.5506 | 0.6577 | 0.8585 | 5.97 |
| `ae` | `hazelnut` | 0.9800 | 0.9859 | 0.8848 | 0.9091 | 1.0000 | 0.8571 | 0.9231 | 0.9444 | 6.03 |
| `ae` | `screw` | 0.8049 | 0.9756 | 0.8918 | 0.4250 | 0.9355 | 0.2437 | 0.3867 | 0.8864 | 5.40 |
| `ae` | `transistor` | 0.6717 | 0.7606 | 0.6183 | 0.7100 | 0.8235 | 0.3500 | 0.4912 | 0.6000 | 15.28 |
| `rd4ad` | `bottle` | **1.0000** | 0.9848 | **0.9573** | **1.0000** | 1.0000 | 1.0000 | **1.0000** | 1.0000 | 21.57 |
| `rd4ad` | `carpet` | 0.9306 | 0.9856 | 0.9299 | 0.8547 | 0.9390 | 0.8652 | 0.9006 | 0.9195 | 21.94 |
| `rd4ad` | `hazelnut` | 0.9975 | 0.9882 | 0.9044 | 0.9636 | 0.9459 | 1.0000 | 0.9722 | 0.9859 | 21.51 |
| `rd4ad` | `screw` | 0.9492 | 0.9894 | 0.9470 | 0.7563 | 0.9878 | 0.6807 | 0.8060 | 0.9447 | 21.48 |
| `rd4ad` | `transistor` | 0.9546 | 0.8308 | 0.7157 | 0.9100 | 0.9697 | 0.8000 | 0.8767 | 0.8837 | 22.19 |
| `patchcore` *(Ref)* | `bottle` | 1.0000 | 0.9872 | 0.9431 | 0.9880 | 0.9844 | 1.0000 | 0.9921 | 1.0000 | 77.59 |
| `patchcore` *(Ref)* | `carpet` | 0.9860 | 0.9894 | 0.9331 | 0.8547 | 0.8462 | 0.9888 | 0.9119 | 0.9829 | 106.36 |
| `patchcore` *(Ref)* | `hazelnut` | 1.0000 | 0.9886 | 0.8892 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 155.53 |
| `patchcore` *(Ref)* | `screw` | 0.9578 | 0.9912 | 0.9562 | 0.8938 | 0.9554 | 0.8992 | 0.9264 | 0.9500 | 121.40 |
| `patchcore` *(Ref)* | `transistor` | 0.9975 | 0.9754 | 0.9487 | 0.9600 | 0.9091 | 1.0000 | 0.9524 | 0.9639 | 82.41 |

---

## Sample Heatmaps & Analysis

Side-by-side grids (`Original | GT Mask | AE | RD4AD | PatchCore`) and failure cases are saved under `results/heatmaps/` (28 grids generated) and ROC/confusion/training plots under `results/plots/` (45 plots generated):

- Bottle defect: `results/heatmaps/bottle_defect_broken_large_000.png`
- Carpet defect: `results/heatmaps/carpet_defect_cut_000.png`
- Failure (missed missing-transistor defect): `results/heatmaps/transistor_FAIL_missed_defect_misplaced_002.png`
- Failure (tiny screw thread scratch): `results/heatmaps/screw_FAIL_missed_defect_thread_side_009.png`
- Failure (normal carpet weave false alarm): `results/heatmaps/carpet_FAIL_false_alarm_good_015.png`

### Empirical Findings
- **Why AE underperforms (`79.88%` Image AUROC):** Pixel-wise MSE blurs fine stochastic textures (`carpet`: `0.6003`, best val MSE `0.0684` vs `0.0044` on `hazelnut`) and misses semantic/structural absences (`transistor`: `0.6717`), while performing strongly only on high-contrast, background-aligned objects (`hazelnut`: `0.9800`, `bottle`: `0.9373`).
- **Why RD4AD excels (`96.64%` Image AUROC, `95.58%` Pixel AUROC):** Distilling frozen multi-scale `wide_resnet50_2` features with cosine similarity captures semantic texture and structural discrepancies while staying invariant to benign brightness/pixel jitter (`carpet` jumps from `0.6003` to `0.9306`; `transistor` jumps from `0.6717` to `0.9546`).
- **Hardest categories:** `transistor` (`RD4AD` Pixel AUROC `0.8308` / PRO `0.7157`) suffers when a transistor is completely missing (`misplaced`), leaving normal-looking bare perfboard where local patches match background copper; `screw` (`RD4AD` Val-Thresh F1 `0.8060` vs Oracle `0.9447`; `PatchCore` lowest AUROC `0.9578`) suffers from tiny thread scratches across arbitrary `360°` rotations; `carpet` (`RD4AD` Image AUROC `0.9306`) has high intra-class texture variance.
- **Accuracy vs. Speed vs. Cost Trade-off:** `AE` is ultra-fast (`7.28 ms/img`, `13.54 MB`) but misses textures/structural shifts; `PatchCore` reaches the highest accuracy (`98.82%` AUROC) with zero gradient training (`11.35 min` coreset fit) but costs `407.13 MB` memory and `108.66 ms/img` (`5×` slower inference than `RD4AD`); `RD4AD` hits the production sweet spot (`96.64%` Image AUROC, `21.74 ms/img`, `183.60 MB`) after a one-time `~4 hr` training cost.

---

## Limitations

- Evaluated on 5 of the 15 MVTec AD categories (`bottle`, `carpet`, `hazelnut`, `screw`, `transistor`) due to the 4 GB VRAM `< 6 GB` hardware plan; `carpet`, `hazelnut`, `screw`, and `transistor` RD4AD models used `120` epochs (`bottle` used `200`).
- Validation threshold uses a fixed 95th percentile of `31–59` normal validation scores, which caused recall gaps on `screw` (`68.07%` recall vs `94.47%` oracle F1) and ~5% false positives on normal test samples.
- Missing-object anomalies (`transistor/misplaced`) challenge purely local multi-scale reconstruction without global spatial positional encoding.

---

## How to Run

### 1. Setup Environment (Windows PowerShell + RTX GPU)
```powershell
cd mvtec-anomaly-detection
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### 2. Verify Hardware & Dataset
Download MVTec AD to `data/mvtec_ad/<category>/{train,test,ground_truth}` and run:
```powershell
python scripts/check_hardware.py
python scripts/verify_data.py
python -m pytest tests/ -v
```

### 3. Train / Build Checkpoints
```powershell
python scripts/train.py --model ae --category bottle
python scripts/train.py --model rd4ad --category bottle
python scripts/train.py --model patchcore --category bottle
# Or run full pipeline:
python scripts/run_all.py
```

### 4. Evaluate & Generate Heatmaps / Plots
```powershell
python scripts/evaluate.py --model rd4ad --category bottle
python scripts/run_all.py --eval-only
```

### 5. Launch Gradio Demo
```powershell
python app.py
```

---

## Resume Summary

> Engineered an end-to-end unsupervised industrial anomaly detection system on MVTec AD in PyTorch using only defect-free training images, implementing a Convolutional Autoencoder, Reverse Distillation (RD4AD), and a PatchCore coreset reference.
> Achieved **96.64% mean Image AUROC**, **95.58% mean Pixel AUROC**, **89.08% PRO**, and **91.11% F1** (validation-selected threshold) across 5 MVTec categories with RD4AD, improving Image AUROC by **+16.76 percentage points** over the Autoencoder (`79.88%`).
> Delivered **5× faster inference** (`21.74 ms/img` vs `108.66 ms/img`) and **55% smaller memory footprint** (`183.60 MB` vs `407.13 MB`) than PatchCore (`98.82%` Image AUROC) on a 4 GB RTX 2050 with AMP enabled.
> Enforced strict train/val/test isolation (18/18 pytest checks passing), category-aware augmentation, connected-component PRO scoring, and failure-case heatmap analysis across 28 side-by-side defect grids.
> Built a modular `src/` pipeline and Gradio web demo (`app.py`) sharing a single `Predictor` interface for real-time normal/defective verdicts and anomaly overlays.
