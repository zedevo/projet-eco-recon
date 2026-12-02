# EcoRestore Gen — Kaggle Free GPU Guide

## Why You Won't Lose Data Between Sessions
On Kaggle, anything saved in `/kaggle/working/` at the end of a **Save & Run All (Commit)** session is **saved permanently as the notebook's Output**. You can attach that Output as an Input to any other notebook in 1 click — **no re-downloading**.

---

## Step 1: Data Prep Notebook (Run Once)
Create a new Kaggle notebook (Internet **ON**, GPU **OFF** is fine) and run:

```python
# 1. Clone/upload EcoRestore_Gen or install dependencies
!pip install -q rasterio pyyaml tqdm scikit-image lpips

# 2. Download ROIs2017_winter (clear + cloudy) directly on Kaggle
!mkdir -p /kaggle/working/raw /kaggle/working/processed
!wget -q -c -P /kaggle/working/raw "ftp://m1554803:m1554803@dataserv.ub.tum.de/ROIs2017_winter_s2.tar.gz"
!wget -q -c -P /kaggle/working/raw "ftp://m1554803:m1554803@dataserv.ub.tum.de/ROIs2017_winter_s2_cloudy.tar.gz"

# 3. Extract
!tar -xzf /kaggle/working/raw/ROIs2017_winter_s2.tar.gz -C /kaggle/working/raw
!tar -xzf /kaggle/working/raw/ROIs2017_winter_s2_cloudy.tar.gz -C /kaggle/working/raw

# 4. Remove tar.gz files to save disk space
!rm /kaggle/working/raw/*.tar.gz
```

Click **Save Version → Save & Run All**. Once it finishes, its `/kaggle/working/` is saved as a reusable Output.

---

## Step 2: Train Variants A, B, C in Parallel
Create **3 separate Kaggle notebooks** (GPU **T4** or **P100**, Internet **ON** for `train_eurosat.py` if needed):
1. Click **Add Input** → attach your **Step 1 Data Prep** notebook output (e.g., `/kaggle/input/ecorestore-data-prep/`).
2. Also upload/attach your `EcoRestore_Gen` code folder.
3. Run the corresponding command with **Save Version → Save & Run All**:

### Notebook 1 — Variant A
```bash
python training/train.py --config configs/config.yaml --variant A
```

### Notebook 2 — Variant B
```bash
python training/train.py --config configs/config.yaml --variant B
```

### Notebook 3 — Variant C + EuroSAT Classifier
```bash
# EuroSAT (~15 min, auto-downloads)
python training/train_eurosat.py --data-dir /kaggle/working/eurosat --output /kaggle/working/checkpoints/eurosat_classifier.pth --epochs 50

# Variant C
python training/train.py --config configs/config.yaml --variant C
```

> **Tip**: `configs/config.yaml` is already set to `128 px`. If a 12-hour Kaggle session finishes before training completes, attach that notebook's Output to a new run and set `resume_from` in `configs/config.yaml` to continue from the latest checkpoint without losing progress.
