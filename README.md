# DSANet - Dual-domain Strip Attention for Image Restoration

DSANet is a PyTorch-based deep learning framework for adverse weather image restoration. It removes **snow** and **haze** from images using a dual-domain strip attention mechanism that processes features in both spatial and frequency domains.

---

## ✨ Highlights

- **Dual-domain processing** — operates on both spatial and frequency-domain features simultaneously
- **Strip attention** — captures long-range horizontal and vertical dependencies using strip-wise attention windows
- **Multi-task** — a single architecture handles both image desnowing and image dehazing
- **State-of-the-art results** — achieves top PSNR/SSIM on CSD, SRRS, Snow100K, ITS, OTS and more

---

## 📁 Project Structure

```
DSANet/
├── Desnowing/                      # Desnowing task
│   ├── main.py                     # Entry point
│   ├── train.py                    # Training loop
│   ├── valid.py                    # Validation loop
│   ├── eval.py                     # Final evaluation & metrics
│   ├── utils.py                    # Helper functions (checkpoints, logging)
│   ├── data/
│   │   ├── data_load.py            # PyTorch Dataset class for snow pairs
│   │   ├── data_augment.py         # Augmentation pipeline
│   │   └── __init__.py
│   ├── models/
│   │   ├── DSANet.py               # Core model architecture
│   │   ├── layers.py               # Strip attention & custom layers
│   │   └── __init__.py
│   └── warmup_scheduler/
│       ├── scheduler.py            # GradualWarmupScheduler
│       └── __init__.py
├── Dehazing/                       # Dehazing task (same structure)
├── pytorch-gradual-warmup-lr/      # Warmup LR scheduler dependency
├── train38.ipynb                   # Google Colab training notebook
└── README.md
```

---

## 🛠️ Installation

**Requirements:** Python 3.8 · PyTorch 1.8.1 · CUDA 10.2 · cuDNN 7.6.5

### 1. Install dependencies

```bash
conda install pytorch=1.8.1 torchvision=0.9.1 -c pytorch
pip install tensorboard einops scikit-image pytorch_msssim opencv-python
```

### 2. Install warmup scheduler

```bash
cd pytorch-gradual-warmup-lr/
python setup.py install
cd ..
```

### 3. Download pre-trained models

Pre-trained weights are available on [Google Drive](https://drive.google.com/drive/folders/1u9PA_SLQO6BxI6MikQz1p19_6fr-LYKd?usp=sharing).

---

## 📂 Dataset Preparation

Organize your dataset in the following structure:

```
data/
├── train/
│   ├── input/        # Snowy / hazy images
│   └── target/       # Clean ground truth images
└── test/
    ├── input/
    └── target/
```

**Supported datasets:**

| Task | Dataset | Download |
|------|---------|----------|
| Desnowing | CSD | [Link](https://github.com/weitingchen83/ICCV2021-Single-Image-Desnowing-HDCWNet) |
| Desnowing | SRRS | [Link](https://github.com/weitingchen83/ICCV2021-Single-Image-Desnowing-HDCWNet) |
| Desnowing | Snow100K | [Link](https://sites.google.com/view/yunfuliu/desnownet) |
| Dehazing | ITS / OTS | [RESIDE](https://sites.google.com/view/reside-dehaze-datasets) |
| Dehazing | Dense-Haze / NH-HAZE | [NTIRE](https://data.vision.ee.ethz.ch/cvl/ntire20/) |
| Deraining | Rain100H | [Link](https://www.icst.pku.edu.cn/struct/Projects/joint_rain_removal.html) |

---

## 🚀 Training

### Desnowing

```bash
cd Desnowing/
python main.py --mode train \
               --data_dir /path/to/dataset \
               --save_dir ./checkpoints \
               --batch_size 8 \
               --num_epochs 200 \
               --lr 2e-4
```

### Dehazing

```bash
cd Dehazing/
python main.py --mode train \
               --data_dir /path/to/dataset \
               --save_dir ./checkpoints \
               --batch_size 8 \
               --num_epochs 200 \
               --lr 2e-4
```

### Google Colab

Open `train38.ipynb` in Google Colab, mount your dataset to Google Drive, and run all cells.

---

## 📊 Evaluation

```bash
cd Desnowing/
python main.py --mode eval \
               --data_dir /path/to/test_dataset \
               --checkpoint ./checkpoints/best_model.pth
```

Outputs **PSNR** and **SSIM** scores for the test set.

---

## 🏆 Results

### Image Desnowing

| Dataset | PSNR | SSIM |
|---------|------|------|
| CSD | 38.09 | 0.99 |
| SRRS | 31.97 | 0.98 |
| Snow100K | 33.70 | 0.95 |

### Image Deraining

| Dataset | PSNR | SSIM |
|---------|------|------|
| Rain100H | 28.07 | — |

### Image Dehazing

| Dataset | PSNR | SSIM |
|---------|------|------|
| ITS | 41.36 | 0.997 |
| OTS | 38.39 | 0.995 |
| Dense-Haze | 16.70 | 0.607 |
| NH-HAZE | 20.51 | 0.801 |
| O-HAZE | 25.79 | 0.940 |
| NH-HAZE2 | 21.63 | 0.841 |
| NHR | 28.08 | 0.978 |

---

## 🧠 Model Architecture

DSANet processes degraded images through three stages:

1. **Feature extraction** — shallow convolutional layers extract low-level features from the input image
2. **Dual-domain strip attention blocks** — the core of the network; each block applies strip attention in both the spatial domain (horizontal + vertical strips) and the frequency domain (via FFT), capturing long-range dependencies that standard convolutions miss
3. **Reconstruction** — features are projected back to image space; the network predicts a residual which is added to the input to produce the clean output

### Key components in `models/layers.py`

- `StripAttention` — applies self-attention along horizontal and vertical strips independently, reducing the quadratic complexity of full self-attention
- `FrequencyBranch` — transforms features into the frequency domain using FFT, applies attention there, and transforms back
- `DualDomainBlock` — fuses outputs from spatial and frequency branches

---

## ⚙️ Key Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--batch_size` | 8 | Training batch size |
| `--num_epochs` | 200 | Total training epochs |
| `--lr` | 2e-4 | Initial learning rate |
| `--patch_size` | 128 | Training patch size |
| `--warmup_epochs` | 3 | Epochs for LR warmup |

---

## 📦 Dependencies

| Package | Version |
|---------|---------|
| Python | 3.8 |
| PyTorch | 1.8.1 |
| torchvision | 0.9.1 |
| CUDA | 10.2 |
| einops | latest |
| scikit-image | latest |
| pytorch_msssim | latest |
| opencv-python | latest |
| tensorboard | latest |

---

