# EcoRestore Gen — Cloud Removal for Satellite Imagery

Implementation of **Fiche 08 — EcoRestore Gen** from the "IA générative visuelle" course project.

## Project Overview

| Aspect | Details |
|--------|---------|
| **Task** | Reconstruct cloud-covered regions in Sentinel-2 satellite images |
| **Architecture** | Conditional DDPM (Denoising Diffusion Probabilistic Model) with U-Net |
| **Variants** | A: Base conditional DDPM<br>B: + Explicit spatial conditioning by cloud mask<br>C: + Preservation loss outside clouds |
| **Data** | SEN12MS-CR (Sentinel-2 RGB bands B4/B3/B2) |
| **Resolution** | 64–128px crops |
| **Evaluation** | Controlled protocol (exact ground truth) + Realistic protocol (temporal pairs) |
| **Downstream Metric** | EuroSAT land-cover classifier agreement |

## Folder Structure

```
EcoRestore_Gen/
├── configs/
│   └── config.yaml           # Main configuration
├── data/
│   └── dataset.py            # PyTorch datasets for controlled/realistic protocols
├── models/
│   └── ddpm.py               # U-Net + Gaussian Diffusion implementation
├── training/
│   ├── train.py              # Main training script (variants A/B/C)
│   └── train_eurosat.py      # EuroSAT classifier for downstream evaluation
├── evaluation/
│   └── evaluate.py           # Full evaluation with metrics
├── scripts/
│   ├── download_data.py      # SEN12MS-CR download & preprocessing
│   └── inference.py          # Inference on new images
├── notebooks/
│   └── EcoRestore_Gen_Colab.ipynb  # Google Colab notebook
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Data

**Option A: SEN12MS-CR (Full Dataset)**
1. Download from [SEN12MS-CR](https://patricktum.github.io/cloud_removal/sen12mscr/)
2. Place tiles in `data/raw/`
3. Run preprocessing:
```bash
python scripts/download_data.py --config configs/config.yaml --process
```

**Option B: Quick Test with EuroSAT**
```bash
# The training script will auto-download EuroSAT for testing
python training/train.py --config configs/config.yaml --variant A
```

### 3. Train Models

Train all three variants:

```bash
# Variant A: Base conditional DDPM
python training/train.py --config configs/config.yaml --variant A

# Variant B: + Mask conditioning
python training/train.py --config configs/config.yaml --variant B

# Variant C: + Preservation loss
python training/train.py --config configs/config.yaml --variant C
```

Key training features:
- Mixed precision (FP16)
- EMA (Exponential Moving Average)
- Cosine LR schedule with warmup
- Hourly checkpointing
- WandB logging (optional)

### 4. Train EuroSAT Classifier (for downstream evaluation)

```bash
python training/train_eurosat.py \
    --data-dir ./data/eurosat \
    --output ./checkpoints/eurosat_classifier.pth \
    --epochs 50
```

### 5. Evaluate

```bash
# Evaluate variant A
python evaluation/evaluate.py \
    --config configs/config.yaml \
    --checkpoint ./checkpoints/variant_A_best.pth \
    --variant A \
    --output ./evaluation_results
```

### 6. Inference on New Images

```bash
python scripts/inference.py \
    --config configs/config.yaml \
    --checkpoint ./checkpoints/variant_C_best.pth \
    --variant C \
    --input ./test_images/cloudy_scene.tif \
    --output ./results/
```

## Google Colab

Open `notebooks/EcoRestore_Gen_Colab.ipynb` in Google Colab for a ready-to-run environment with:
- GPU setup verification
- Dependency installation
- EuroSAT-based quick testing
- Full training commands

## Configuration

Edit `configs/config.yaml` to adjust:

- **Data**: crop size, ROI regions, cloud detection threshold, partitioning
- **Model**: U-Net architecture (channels, attention, res blocks)
- **Diffusion**: timesteps, noise schedule, DDIM steps
- **Training**: batch size, learning rate, total steps, EMA
- **Evaluation**: metrics, coverage bins, downstream classifier

## Variants Details

| Variant | Mask Conditioning | Image Conditioning | Preservation Loss |
|---------|-------------------|---------------------|-------------------|
| A (Reference) | ❌ | ✅ | ❌ |
| B | ✅ | ✅ | ❌ |
| C | ✅ | ✅ | ✅ |

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| PSNR/SSIM | In cloudy regions (controlled + realistic protocols) |
| Preservation Error | L1 error outside cloud mask |
| Classifier Agreement | EuroSAT prediction match rate |
| Diversity | LPIPS between multiple samples |
| Uncertainty | Pixel-wise variance across samples |

## Compute Requirements

- **GPU**: ~30h/week on Kaggle/Colab (per account)
- **Team of 3**: ~90h/week if distributed
- **Recommendations**:
  - Use mixed precision (`mixed_precision: true`)
  - Save checkpoints hourly (`save_interval: 5000`)
  - Use DDIM sampling (`ddim_steps: 100-250`)
  - Document actual GPU time in report

## Deliverables Checklist

- [ ] Source code (documented)
- [ ] Training scripts & configs
- [ ] Trained models A/B/C (weights + checkpoints)
- [ ] Generated/restored images with metadata
- [ ] Ablation study (A vs B vs C)
- [ ] Leakage control (geographic partitioning)
- [ ] Failure analysis & artifact discussion
- [ ] Scientific report (article format)
- [ ] Data card (fiche de données)

## References

- [SEN12MS-CR Dataset](https://patricktum.github.io/cloud_removal/sen12mscr/)
- [Denoising Diffusion PyTorch](https://github.com/lucidrains/denoising-diffusion-pytorch)
- [EuroSAT](https://github.com/phelber/EuroSAT)
- [StyleGAN2-ADA](https://github.com/NVlabs/stylegan2-ada-pytorch) (for reference architecture)

## License

Academic project — follow SEN12MS-CR and EuroSAT license terms for data redistribution.