# Pneumonia Classification using PyTorch

A binary image classification model built with PyTorch and a fine-tuned EfficientNet backbone to detect pneumonia from chest X-ray scans — distinguishing between Normal and Pneumonia cases on a dataset of ~5,600 radiographic images.

> **Disclaimer:** This model and dataset are strictly for educational purposes. They cannot and must not be used to diagnose pneumonia or any pulmonary condition in a clinical context.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Scientific Rationale](#2-scientific-rationale)
3. [Dataset](#3-dataset)
4. [Approach & Architecture](#4-approach--architecture)
5. [Training Configuration](#5-training-configuration)
6. [Results](#6-results)
7. [Project Structure](#7-project-structure)
8. [Installation & Usage](#8-installation--usage)
9. [Step-by-Step Walkthrough](#9-step-by-step-walkthrough)
10. [Limitations](#10-limitations)
11. [References](#11-references)

---

## 1. Project Overview

This project implements a transfer learning pipeline on top of a pre-trained EfficientNet convolutional neural network to classify chest X-ray images into two categories:

- **Normal** — healthy patient
- **Pneumonia** — bacterial or viral pulmonary infection

The model is fine-tuned on a publicly available chest X-ray dataset of ~5,600 images. A custom PyTorch trainer manages the training loop, and performance is monitored through accuracy and loss curves plotted across epochs.

---

## 2. Scientific Rationale

### Why Transfer Learning

Training a deep CNN from scratch on ~5,600 medical images would result in overfitting. Transfer learning solves this by initializing the network with weights learned from ImageNet — encoding general-purpose visual features (edges, textures, gradients) that transfer reliably to grayscale medical imaging domains.

### Why EfficientNet

EfficientNet introduces **compound scaling**: rather than arbitrarily increasing depth, width, or input resolution, it scales all three dimensions jointly using a fixed ratio derived from a neural architecture search.

```
EfficientNet Compound Scaling:
  depth    d = alpha ^ phi
  width    w = beta  ^ phi
  resolution r = gamma ^ phi

  subject to: alpha * beta^2 * gamma^2 ≈ 2
```

This produces a family of models (B0–B7) that achieve higher accuracy per FLOP than ResNet, VGG, or Inception at equivalent computational budgets.

| Model | Parameters | ImageNet Top-1 | Suitable for |
|---|---|---|---|
| ResNet-18 | 11.2M | 69.8% | Small datasets, fast training |
| ResNet-50 | 25.6M | 76.1% | General purpose |
| EfficientNet-B0 | 5.3M | 77.1% | Efficiency-accuracy balance |
| EfficientNet-B4 | 19.3M | 82.9% | High accuracy, moderate cost |

EfficientNet-B0 or B4 delivers ImageNet accuracy competitive with much larger models, making it an excellent choice for medical imaging tasks where accuracy matters but compute is constrained.

### Binary Classification — Key Metric

For pneumonia detection, the evaluation priority is:

| Metric | Clinical Meaning |
|---|---|
| Recall (Sensitivity) | Fraction of pneumonia cases correctly detected |
| Precision | Fraction of positive predictions that are correct |
| F1-Score | Harmonic mean — balanced measure |
| Accuracy | Overall correctness (valid here given ~balanced classes) |

Missing a pneumonia case (False Negative) carries a higher cost than a false alarm. **Recall on the Pneumonia class is the primary metric.**

---

## 3. Dataset

- **Source:** Chest X-Ray Images (Pneumonia) — available on Kaggle
- **Total images:** ~5,600 grayscale chest X-ray scans
- **Classes:** Normal, Pneumonia (binary)
- **Input format:** JPEG/PNG, grayscale → resized to model input size

### Class Distribution (approximate)

| Class | Count | Share |
|---|---|---|
| Normal | ~1,341 | ~27% |
| Pneumonia | ~3,875 | ~73% |

The dataset is imbalanced in favor of the Pneumonia class, which is representative of real clinical screening contexts where positive cases are over-sampled for training purposes.

---

## 4. Approach & Architecture

### Custom Dataset Class

```python
import os
from PIL import Image
from torch.utils.data import Dataset

class ChestXRayDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.classes = ['NORMAL', 'PNEUMONIA']
        self.samples = []

        for label, cls in enumerate(self.classes):
            cls_dir = os.path.join(root_dir, cls)
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith(('.jpeg', '.jpg', '.png')):
                    self.samples.append((os.path.join(cls_dir, fname), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label
```

### Image Transformations

```python
from torchvision import transforms

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
```

### Model — EfficientNet Fine-Tuning

```python
import torch
import torch.nn as nn
from torchvision import models

# Load pre-trained EfficientNet-B0
efficientnet = models.efficientnet_b0(pretrained=True)

# Replace classifier head for binary classification
in_features = efficientnet.classifier[1].in_features
efficientnet.classifier = nn.Sequential(
    nn.Dropout(p=0.2, inplace=True),
    nn.Linear(in_features, 2)
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
efficientnet = efficientnet.to(device)
```

All backbone parameters remain trainable (full fine-tuning). The classifier head is replaced to output 2 logits for binary classification.

---

## 5. Training Configuration

| Hyperparameter | Value |
|---|---|
| Model | EfficientNet-B0 (ImageNet pre-trained) |
| Optimizer | Adam |
| Loss function | Cross-Entropy |
| Input resolution | 224 × 224 |
| Batch size | Configurable (default: 32) |
| Device | CUDA / CPU |

```python
import torch.optim as optim

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(efficientnet.parameters(), lr=1e-4)
```

### Custom Trainer

```python
class Trainer:
    def __init__(self, model, criterion, optimizer, device):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.history = {'train_loss': [], 'val_loss': [],
                        'train_acc': [], 'val_acc': []}

    def train_epoch(self, loader):
        self.model.train()
        running_loss, correct, total = 0.0, 0, 0

        for images, labels in loader:
            images, labels = images.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        return running_loss / len(loader), correct / total

    def evaluate(self, loader):
        self.model.eval()
        running_loss, correct, total = 0.0, 0, 0

        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                running_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        return running_loss / len(loader), correct / total

    def fit(self, train_loader, val_loader, epochs):
        for epoch in range(epochs):
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc = self.evaluate(val_loader)

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)

            print(f"Epoch {epoch+1}/{epochs} | "
                  f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
```

### Performance Visualization

```python
import matplotlib.pyplot as plt

def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_title('Loss over Epochs')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()

    axes[1].plot(history['train_acc'], label='Train Accuracy')
    axes[1].plot(history['val_acc'], label='Val Accuracy')
    axes[1].set_title('Accuracy over Epochs')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig('results/training_curves.png')
    plt.show()
```

---

## 6. Results

The fine-tuned EfficientNet model achieves high classification accuracy on the validation set, with strong performance on the Pneumonia class specifically.

### Inference on a New Image

```python
from PIL import Image
from torchvision import transforms
import torch

def predict(model, image_path, device):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert('RGB')
    tensor = transform(image).unsqueeze(0).to(device)

    class_names = ['Normal', 'Pneumonia']
    model.eval()
    with torch.no_grad():
        output = model(tensor)
        _, predicted = torch.max(output, 1)

    return class_names[predicted.item()]
```

---

## 7. Project Structure

```
Pneumonia-Classification-using-PyTorch/
├── data/
│   ├── train/
│   │   ├── NORMAL/
│   │   └── PNEUMONIA/
│   ├── val/
│   │   ├── NORMAL/
│   │   └── PNEUMONIA/
│   └── test/
│       ├── NORMAL/
│       └── PNEUMONIA/
├── notebook/
│   └── Pneumonia_Classification.ipynb     # Main project notebook
├── models/
│   └── efficientnet_pneumonia.pth         # Saved model weights
├── results/
│   └── training_curves.png                # Loss and accuracy plots
├── requirements.txt
└── README.md
```

> The dataset is not included in this repository. Download it from Kaggle and place the class folders under `data/train/`, `data/val/`, and `data/test/`.

---

## 8. Installation & Usage

### Requirements

```bash
pip install -r requirements.txt
```

```
torch==2.0.1
torchvision==0.15.2
Pillow==10.0.0
numpy==1.25.2
matplotlib==3.7.2
scikit-learn==1.3.0
jupyter==1.0.0
```

### Run the notebook

```bash
jupyter notebook notebook/Pneumonia_Classification.ipynb
```

### Save and reload the model

```python
# Save
torch.save(efficientnet.state_dict(), 'models/efficientnet_pneumonia.pth')

# Reload
efficientnet = models.efficientnet_b0()
efficientnet.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(in_features, 2)
)
efficientnet.load_state_dict(torch.load('models/efficientnet_pneumonia.pth'))
efficientnet.eval()
```

---

## 9. Step-by-Step Walkthrough

The notebook is organized into the following sequential steps:

| Step | Description |
|---|---|
| 1 | Configurations — environment setup, hyperparameter definitions |
| 2 | Data Processing — image transforms, DataLoader instantiation |
| 3 | Model Fine-Tuning — EfficientNet loading, classifier head replacement |
| 4 | Trainer Development — custom training and evaluation loop class |
| 5 | Evaluation — training execution, loss/accuracy curve plotting |

**Prerequisites:** Python proficiency, basic understanding of CNNs and the PyTorch framework.

---

## 10. Limitations

- **Not for clinical use.** This model cannot and must not be used to diagnose pneumonia in real patients.
- **Binary scope.** The model distinguishes only Normal vs. Pneumonia — it does not differentiate between bacterial and viral pneumonia, nor detect COVID-19 specifically.
- **Class imbalance.** The dataset skews ~73% toward Pneumonia. Without explicit weighting or resampling, the model may be biased toward the majority class.
- **Grayscale converted to RGB.** X-ray images are grayscale; they are replicated across 3 channels to match ImageNet normalization expectations — a pragmatic approximation.
- **No external validation.** Performance has not been tested on images from different scanners, hospitals, or demographic cohorts.
- **Single modality.** Clinical pneumonia diagnosis integrates radiology, blood tests, and clinical symptoms — not X-ray alone.

---

## 11. References

[1] Tan, M. and Le, Q., 2019. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. In *Proceedings of the 36th International Conference on Machine Learning (ICML)*, pp.6105–6114.

[2] Kermany, D.S. et al., 2018. Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. *Cell*, 172(5), pp.1122–1131.

[3] Chest X-Ray Images (Pneumonia) Dataset — [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

[4] PyTorch Documentation — [https://pytorch.org/docs/stable/index.html](https://pytorch.org/docs/stable/index.html)

[5] Coursera Guided Project — Pneumonia Classification using PyTorch, instructor: Parth Dhameliya.

---

*This project was completed as part of a Coursera guided project curriculum. For questions, open an issue in the repository.*
