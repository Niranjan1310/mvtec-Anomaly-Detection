# Industrial Anomaly Detection on MVTec AD

Unsupervised surface defect detection and localization in PyTorch. Models are trained **only on defect-free (`good`) images** across 5 MVTec AD categories (`bottle`, `carpet`, `hazelnut`, `screw`, `transistor`), using a held-out validation split (`15%` normal images) to set the classification threshold automatically.

---

## Architecture

```mermaid
flowchart LR
    A["Normal Images (train/good)"] --> B["Preprocess (256x256)"]
    B --> C{"Model"}
    C --> D["Autoencoder (AE)"]
    C --> E["Reverse Distillation (RD4AD)"]
    C --> F["PatchCore (Coreset Ref)"]
    D --> G["Anomaly Map + Score"]
    E --> G
    F --> G
    G --> H["Val Threshold (95th %ile)"]
    H --> I["Normal / Defective + Heatmap"]
```

- **Convolutional Autoencoder (`ae`):** Trained from scratch with MSE loss; defects show high reconstruction error.
- **Reverse Distillation (`rd4ad`):** Frozen `wide_resnet50_2` teacher (`layer1`–`layer3`) paired with a trainable bottleneck and reversed student decoder trained via multi-scale cosine similarity loss.
- **PatchCore (`patchcore`, Reference):** No training required; builds a `10%` greedy coreset memory bank from frozen `wide_resnet50_2` (`layer2`–`layer3`) features and scores via nearest-neighbor distance.

---

## Results Summary (5 MVTec AD Categories)

Averaged across `bottle`, `carpet`, `hazelnut`, `screw`, and `transistor` (256x256, RTX 2050 4 GB with AMP):

| Model | Image AUROC | Pixel AUROC | PRO | Accuracy (Val) | F1 (Val) | Speed (ms/img) | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Autoencoder** | 79.88% | 87.85% | 73.10% | 67.59% | 65.62% | 7.28 | 13.54 |
| **RD4AD** | **96.64%** | **95.58%** | **89.08%** | **89.69%** | **91.11%** | 21.88 | 183.60 |
| **PatchCore** *(Ref)* | 98.82% | 98.64% | 93.41% | 93.93% | 95.66% | 108.66 | 407.13 |

Full per-category metrics, ROC/confusion/training plots, and side-by-side heatmaps are saved in `results/`.

---

## How to Run

### 1. Setup Environment
```powershell
cd mvtec-anomaly-detection
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Verify Data, Hardware & Tests
Place MVTec AD category folders under `data/mvtec_ad/<category>/{train,test,ground_truth}` and run:
```powershell
python scripts/check_hardware.py
python scripts/verify_data.py
python -m pytest tests/ -v
```

### 3. Train & Evaluate
Train or evaluate a single model and category:
```powershell
python scripts/train.py --model rd4ad --category bottle
python scripts/evaluate.py --model rd4ad --category bottle
```
Or run the full pipeline across all 3 models and 5 categories:
```powershell
python scripts/run_all.py
# Or re-evaluate existing checkpoints and regenerate plots/heatmaps:
python scripts/run_all.py --eval-only
```

### 4. Launch Web Demo
```powershell
python app.py
```
Then open `http://127.0.0.1:8000` in your browser.

---

## Project Structure

```text
mvtec-anomaly-detection/
├── app.py                 # FastAPI backend server
├── frontend/              # Vanilla HTML / CSS / JS UI (index.html, style.css, app.js)
├── configs/default.yaml   # Hyperparameters and paths
├── requirements.txt       # Python + CUDA dependencies
├── src/                   # Core modules (data, models, training, inference, evaluation, plots)
├── scripts/               # CLI tools (hardware check, data check, train, evaluate, run_all)
├── tests/                 # Unit tests (dataset splits, model shapes, metrics)
├── notebooks/             # Analysis notebook (imports from src/)
├── checkpoints/           # Saved best.pt weights and val thresholds
└── results/               # metrics.csv, plots/, heatmaps/, logs/
```
