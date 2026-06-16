# Scene-15 Recognition — Computer Vision Project

A multi-model scene recognition system trained on the **Scene-15 dataset** (4,485 images, 15 categories). Compares traditional machine learning against deep learning and transfer learning approaches, with a weighted ensemble as the final predictor.

---

## Overview

```
Scene Image
     |
     ▼
┌─────────────────────────────────────────────┐
│  Traditional ML          Deep Learning       │
│  HOG + Color Histogram   Custom CNN          │
│  PCA (200 components)    ResNet-18           │
│  SVM (RBF kernel)        MobileNetV2         │
└─────────────────────────────────────────────┘
                     |
                     ▼
          Weighted Ensemble
                     |
                     ▼
        Predicted Scene + Confidence %
```

---

## Scene Categories

| ID | Class | ID | Class |
|---|---|---|---|
| 00 | Bedroom | 08 | Buildings |
| 01 | Suburb | 09 | Mountain |
| 02 | Industrial | 10 | Open Country |
| 03 | Kitchen | 11 | City Center |
| 04 | Living Room | 12 | Skyscrapers |
| 05 | Coast | 13 | Office |
| 06 | Forest | 14 | Supermarket |
| 07 | Highway | | |

---

## Models

### Traditional ML — SVM
- **Features:** HOG (Histogram of Oriented Gradients) + Color Histogram (per channel, 32 bins)
- **Dimensionality Reduction:** PCA → 200 components
- **Classifier:** SVM with RBF kernel (C=10, gamma='scale')

### Deep Learning — Custom CNN (from scratch)

```
Input (128×128×3)
Conv2d(3→32) → Conv2d(32→32) → MaxPool → Dropout
Conv2d(32→64) → Conv2d(64→64) → MaxPool → Dropout
Conv2d(64→128) → Conv2d(128→128) → MaxPool → Dropout
Conv2d(128→256) → AdaptiveAvgPool
Linear(256→512) → Dropout → Linear(512→15)
```

### Transfer Learning — ResNet-18 & MobileNetV2
- Pretrained on ImageNet
- Fine-tuned classifier head: `Linear(in_features→256) → ReLU → Linear(256→15)`

### Ensemble
Weighted average of predicted probabilities from all 3 deep learning models.

---

## Training Configuration

| Parameter | Value |
|---|---|
| Image Size | 128 × 128 |
| Batch Size | 64 |
| Epochs | 15 (Early Stopping, patience=3) |
| Optimizer | Adam (lr=1e-3, weight_decay=1e-4) |
| Scheduler | ReduceLROnPlateau (patience=3, factor=0.5) |
| Loss | CrossEntropyLoss |
| Train / Val / Test | 70% / 15% / 15% |

### Data Augmentation (Training only)
- Random Horizontal Flip (p=0.5)
- Random Rotation (±10°)
- Color Jitter (brightness, contrast, saturation ±0.2)
- Normalize (ImageNet mean & std)

---

## Analysis & Visualizations

The notebook generates the following outputs:

| File | Description |
|---|---|
| `class_distribution.png` | Image count per class |
| `sample_images.png` | 3 sample images per class |
| `Custom_CNN_history.png` | Training & validation curves |
| `ResNet-18_history.png` | Training & validation curves |
| `MobileNetV2_history.png` | Training & validation curves |
| `model_comparison.png` | Accuracy bar chart across all models |
| `Ensemble_Model_cm.png` | Confusion matrix (raw + normalized) |
| `confidence_analysis.png` | Confidence distribution & per-class analysis |
| `error_analysis.png` | High-confidence misclassified samples |

---

## Tech Stack

| Component | Library |
|---|---|
| Deep Learning | `PyTorch`, `torchvision` |
| Traditional ML | `scikit-learn` (SVM, PCA) |
| Computer Vision | `OpenCV` |
| Visualization | `matplotlib`, `seaborn` |
| Data Processing | `numpy`, `pandas` |
| Progress Bars | `tqdm` |

---

## Dataset

This project uses the **Scene-15** dataset (also known as the 15-Scene Categories dataset).

Download it from: [https://figshare.com/articles/dataset/15-Scene_Image_Dataset/7007177](https://figshare.com/articles/dataset/15-Scene_Image_Dataset/7007177)

After downloading, place the zip file in the working directory. The notebook will extract it automatically when run in Google Colab.

---

## Usage

1. Open `scene15_project.ipynb` in Google Colab
2. Run Cell 1 (imports)
3. In Cell 2, upload `15-Scene.zip` when prompted
4. Run all remaining cells sequentially

> **Note:** GPU runtime recommended (Runtime → Change runtime type → T4 GPU) to speed up training.

---

## Disclaimer

This project is built for **educational and research purposes** as part of an Artificial Intelligence Systems Design course.

---

## Author

Built with Python, PyTorch, and scikit-learn.
