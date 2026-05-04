<div align="center">

<h1>🧠 MAVIS</h1>
<h2>Multi-Architecture Visual Intelligence System</h2>

<p><em>A progressive visual intelligence framework that evolves from a simple CNN baseline to a sophisticated Mixture-of-Experts system with multi-resolution processing, RL-based dynamic gating, Transformer fusion, and knowledge distillation — all trained on CIFAR-10.</em></p>

<p>
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.10-orange?logo=pytorch" alt="PyTorch">
  <img src="https://img.shields.io/badge/Dataset-CIFAR--10-yellow" alt="CIFAR-10">
  <img src="https://img.shields.io/badge/SimpleCNN-74.39%25-green" alt="SimpleCNN">
  <img src="https://img.shields.io/badge/MAVIS_v1-78.58%25-brightgreen" alt="MAVIS v1">
  <img src="https://img.shields.io/badge/MAVIS_ADV-66.49%25-blue" alt="MAVIS ADV">
  <img src="https://img.shields.io/badge/GPU-Tesla%20T4-76b900?logo=nvidia" alt="GPU">
  <img src="https://img.shields.io/badge/Platform-Google%20Colab-orange?logo=googlecolab" alt="Colab">
</p>

</div>

---

## 📖 Table of Contents

- [Overview](#overview)
- [System Evolution](#system-evolution)
- [Architecture Details](#architecture-details)
- [Stage 1 — SimpleCNN Baseline](#stage-1--simplecnn-baseline)
- [Stage 2 — MAVIS v1 (MoE + Attention Fusion)](#stage-2--mavis-v1-moe--attention-fusion)
- [Stage 3 — Knowledge Distillation](#stage-3--knowledge-distillation)
- [Stage 4 — MAVIS ADV (Advanced MoE)](#stage-4--mavis-adv-advanced-moe)
- [Results Summary](#results-summary)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Key Insights](#key-insights)
- [References](#references)

---

## 🔍 Overview

**MAVIS (Multi-Architecture Visual Intelligence System)** is a research framework that progressively builds from a simple CNN to a sophisticated mixture-of-experts visual classification system. The project explores four key modern deep learning concepts applied to CIFAR-10 image classification:

1. **Multi-CNN Backbone** — parallel expert networks operating at different feature scales
2. **Gating Network** — dynamic routing that decides which experts to trust per input
3. **Attention / Transformer Fusion** — learned weighted combination of expert outputs
4. **Knowledge Distillation** — a stronger teacher transfers soft knowledge to the student
5. **Reinforcement Learning Gating** — reward-based routing where correct predictions reinforce expert selection
6. **Multi-Resolution Processing** — same image processed at 3 different spatial scales

### ✨ Key Features

- 📈 Progressive design: Simple CNN → MAVIS v1 → Distilled MAVIS → MAVIS ADV
- 🎯 **78.58% test accuracy** after knowledge distillation (vs. 74.39% baseline)
- 🔀 **Mixture of Experts** with dynamic gating per image
- 🤖 **RL-based gating** — reward signal trains the router
- 🔭 **Multi-resolution inputs** — 16×16, 32×32, 64×64 simultaneously
- 🤝 **Transformer fusion** with learnable CLS token across expert outputs

---

## 🔄 System Evolution

```
Stage 1            Stage 2            Stage 3            Stage 4
─────────          ─────────────      ──────────────     ──────────────────
SimpleCNN          MAVIS v1           MAVIS + Distill    MAVIS ADV
                                                         
Single path        Multi-backbone     Teacher-Student    Multi-Resolution
Conv → Pool        + Gating           ResNet18→MAVIS     + RL Gating
→ FC              + Attention         Soft label KL      + Top-K Router
                   Fusion             + Hard CE           + Transformer Fusion
                                                          + RL reward signal

74.39%             ~75% (20 ep)       78.58%             66.49%
```

---

## 🏗️ Architecture Details

### Complete System Diagram (MAVIS ADV)

```
┌──────────────────────────────────────────────────────────────────┐
│                         INPUT IMAGE                              │
│                    x ∈ R^(B×3×32×32)                            │
└───────────────────────────┬──────────────────────────────────────┘
                            │
            ┌───────────────▼────────────────┐
            │         MultiRes Module        │
            │                                │
            │  x_small = interpolate(x,16)   │
            │  x_mid   = x (original 32×32)  │
            │  x_large = interpolate(x,64)   │
            └──────┬──────────┬──────────────┘
                   │          │            └──────────────┐
                   ▼          ▼                           ▼
            Expert(x_small) Expert(x_mid)         Expert(x_large)
            Conv→Pool→FC    Conv→Pool→FC          Conv→Pool→FC
            [B,128]         [B,128]               [B,128]
                   │          │                           │
                   └──────────┴───────────────────────────┘
                                      │
                   ┌──────────────────▼─────────────────┐
                   │           RLGating(x)               │
                   │                                     │
                   │  Conv → ReLU → AvgPool → Flatten    │
                   │  → Linear(16,3) → Softmax           │
                   │                                     │
                   │  probs: [B,3]                       │
                   │  action: Categorical sample         │
                   │  log_prob: for RL reward            │
                   └──────────────────┬─────────────────┘
                                      │
                   ┌──────────────────▼─────────────────┐
                   │           TopKRouter (k=2)          │
                   │                                     │
                   │  Select top-2 experts by prob       │
                   │  Normalize weights within top-2     │
                   │  Weighted sum of selected features  │
                   └──────────────────┬─────────────────┘
                                      │
                   ┌──────────────────▼─────────────────┐
                   │        TransformerFusion            │
                   │                                     │
                   │  [f1,f2,f3] → stack [B,3,128]      │
                   │  Prepend CLS token [B,1,128]        │
                   │  → TransformerEncoder (2 layers)    │
                   │  → Take CLS output [B,128]          │
                   └──────────────────┬─────────────────┘
                                      │
                   ┌──────────────────▼─────────────────┐
                   │        Classifier Head              │
                   │  Linear(128,10) → logits            │
                   └──────────────────┬─────────────────┘
                                      │
                      CE Loss + RL Loss (reward-weighted)
```

---

## 📐 Stage 1 — SimpleCNN Baseline

A compact two-layer CNN serving as the performance baseline:

```python
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool  = nn.MaxPool2d(2, 2)
        self.adapt = nn.AdaptiveAvgPool2d((1, 1))   # ensures fixed size regardless of input
        self.fc1   = nn.Linear(64, 256)
        self.fc2   = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # 32×32 → 16×16, ch: 3→32
        x = self.pool(F.relu(self.conv2(x)))   # 16×16 → 8×8, ch: 32→64
        x = self.adapt(x)                       # → 1×1
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)
```

### SimpleCNN Training

```python
device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model     = SimpleCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
```

| Property | Value |
|---|---|
| Epochs | 200 |
| Batch size | 64 |
| Optimizer | Adam, lr=1e-3 |
| Augmentation | RandomCrop(32, pad=4), RandomHorizontalFlip |
| Final train loss | 0.5574 |
| **Test accuracy** | **74.39%** |

### SimpleCNN Training Curve (Selected Epochs)

| Epoch | Loss |
|---|---|
| 1 | 1.1602 |
| 50 | 0.7602 |
| 100 | 0.6454 |
| 150 | 0.5897 |
| 200 | 0.5574 |

---

## 🧩 Stage 2 — MAVIS v1 (MoE + Attention Fusion)

### Multi-Backbone (Three Parallel Experts)

```python
class MultiBackbone(nn.Module):
    def __init__(self):
        super().__init__()

        # Expert 1: standard 2-layer CNN → 64-dim
        self.b1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        # Expert 2: deeper 3-layer CNN → 128-dim
        self.b2 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        # Expert 3: lightweight 1-layer CNN → 32-dim
        self.b3 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

    def forward(self, x):
        f1 = self.b1(x).view(x.size(0), -1)   # [B, 64]
        f2 = self.b2(x).view(x.size(0), -1)   # [B, 128]
        f3 = self.b3(x).view(x.size(0), -1)   # [B, 32]
        return [f1, f2, f3]
```

### Gating Network (Dynamic Expert Weighting)

```python
class GatingNetwork(nn.Module):
    def __init__(self, num_models=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(16, num_models),
            nn.Softmax(dim=1)            # Output: [B, 3] weights summing to 1
        )

    def forward(self, x):
        return self.net(x)
```

The gating network sees the raw image and produces a **soft routing distribution** over the 3 experts. Each image gets a different mix of experts based on its content.

### Attention Fusion

```python
class AttentionFusion(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()

        # Project all expert outputs to the same dimension
        self.proj = nn.ModuleList([
            nn.Linear(64, out_dim),    # for expert 1
            nn.Linear(128, out_dim),   # for expert 2
            nn.Linear(32, out_dim),    # for expert 3
        ])

        # Learn to weight the projected features
        self.attn = nn.Sequential(
            nn.Linear(out_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 3)
        )

    def forward(self, features):
        proj_feats = [p(f) for p, f in zip(self.proj, features)]
        stacked    = torch.stack(proj_feats, dim=1)   # [B, 3, 256]

        # Attention weights from mean-pooled representation
        weights = torch.softmax(self.attn(stacked.mean(dim=1)), dim=1)
        weights = weights.unsqueeze(-1)   # [B, 3, 1]

        # Weighted sum of expert projections
        fused = (stacked * weights).sum(dim=1)   # [B, 256]
        return fused
```

### MAVIS v1 Complete Model

```python
class MAVIS(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.backbone   = MultiBackbone()
        self.gating     = GatingNetwork()
        self.fusion     = AttentionFusion()
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)           # [f1, f2, f3]
        gate     = self.gating(x)             # [B, 3] soft weights

        # Multiply each expert's features by its gating weight
        weighted_feats = [f * gate[:, i].unsqueeze(1)
                          for i, f in enumerate(features)]

        fused = self.fusion(weighted_feats)   # [B, 256]
        return self.classifier(fused)
```

### MAVIS v1 Training

| Property | Value |
|---|---|
| Epochs | 20 |
| Optimizer | AdamW, lr=1e-3, weight_decay=1e-4 |
| Final loss (ep 20) | 0.7011 |

---

## 👨‍🏫 Stage 3 — Knowledge Distillation

### Teacher Model (ResNet18 adapted for CIFAR-10)

```python
import torchvision.models as models

teacher_model = models.resnet18(pretrained=True)

# Adapt for 32×32 CIFAR-10 images
teacher_model.conv1  = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
teacher_model.maxpool = nn.Identity()   # Remove downsample — images already small
teacher_model.fc     = nn.Linear(512, 10)

teacher_model = teacher_model.to(device)
```

Teacher is trained for 10 epochs on CIFAR-10:

| Epoch | Teacher Loss |
|---|---|
| 1 | 0.8350 |
| 5 | 0.3186 |
| **10** | **0.2034** |

### Distillation Loss Function

```python
def distillation_loss(student_logits, teacher_logits, labels, T=4.0, alpha=0.7):
    """
    T:     temperature — higher T softens probability distribution
    alpha: weight for soft loss (1-alpha for hard label loss)
    """
    # Soft targets from teacher (detach — no gradient through teacher)
    teacher_probs    = F.softmax(teacher_logits / T, dim=1).detach()
    student_log_probs = F.log_softmax(student_logits / T, dim=1)

    # KL divergence between student and teacher distributions
    soft_loss = F.kl_div(
        student_log_probs,
        teacher_probs,
        reduction='batchmean'
    ) * (T * T)   # Scale by T² to maintain gradient magnitude

    # Standard cross-entropy with ground truth labels
    hard_loss = F.cross_entropy(student_logits, labels)

    return alpha * soft_loss + (1 - alpha) * hard_loss
```

**Why knowledge distillation works:**
- Temperature T>1 softens the teacher's output distribution
- Soft labels encode inter-class relationships ("this image looks 80% car, 15% truck")
- The student learns these richer signals, not just hard 0/1 labels
- Result: better generalization than training on hard labels alone

### Distillation Training (30 Epochs)

| Epoch | Student Loss |
|---|---|
| 1 | 3.1186 |
| 10 | 2.4243 |
| 20 | 2.1308 |
| **30** | **1.9422** |

**Post-distillation test accuracy: 78.58%** (vs. 74.39% baseline — **+4.19 pp improvement**)

---

## 🚀 Stage 4 — MAVIS ADV (Advanced MoE)

### Multi-Resolution Processing

```python
class MultiRes(nn.Module):
    def forward(self, x):
        x_small = F.interpolate(x, size=16)   # Low-res: global context
        x_mid   = x                            # Original 32×32
        x_large = F.interpolate(x, size=64)   # High-res: fine details
        return x_small, x_mid, x_large
```

Each resolution reveals different information:
- **16×16** — coarse global shape and color
- **32×32** — standard detail level
- **64×64** — fine-grained textures and edges

### Expert Network (Shared Architecture)

```python
class Expert(nn.Module):
    def __init__(self, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Linear(64, out_dim)

    def forward(self, x):
        return self.fc(self.net(x).view(x.size(0), -1))
```

### RL-Based Gating Network

```python
class RLGating(nn.Module):
    def __init__(self, num_experts=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
            nn.Linear(16, num_experts)
        )

    def forward(self, x):
        logits   = self.net(x)
        probs    = F.softmax(logits, dim=1)
        dist     = torch.distributions.Categorical(probs)
        action   = dist.sample()         # Discrete expert selection
        log_prob = dist.log_prob(action) # For REINFORCE gradient
        return probs, action, log_prob
```

The RL gating treats expert selection as a **policy gradient problem**. The reward is whether the prediction was correct — correct predictions receive reward=1, wrong predictions receive reward=0.

### Top-K Router (Hard Sparse Routing)

```python
class TopKRouter(nn.Module):
    def __init__(self, k=2):
        super().__init__()
        self.k = k

    def forward(self, probs, features):
        stacked = torch.stack(features, dim=1)   # [B, M, D]
        topk_vals, topk_idx = torch.topk(probs, self.k, dim=1)

        # Normalize weights within selected top-k experts
        weights = topk_vals / (topk_vals.sum(dim=1, keepdim=True) + 1e-8)

        out = 0
        for i in range(self.k):
            idx = topk_idx[:, i]
            f   = stacked[torch.arange(stacked.size(0)), idx]
            out += f * weights[:, i].unsqueeze(1)

        return out   # Weighted sum of top-2 experts
```

### Transformer Fusion with CLS Token

```python
class TransformerFusion(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        encoder = nn.TransformerEncoderLayer(d_model=dim, nhead=4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder, num_layers=2)
        self.cls = nn.Parameter(torch.randn(1, 1, dim))   # Learnable CLS token

    def forward(self, features):
        x   = torch.stack(features, dim=1)        # [B, 3, 128]
        cls = self.cls.expand(x.size(0), -1, -1)  # [B, 1, 128]
        x   = torch.cat([cls, x], dim=1)          # [B, 4, 128]
        out = self.transformer(x)
        return out[:, 0]                           # CLS token output [B, 128]
```

The CLS token aggregates information from all 3 expert outputs via self-attention — a mechanism borrowed directly from BERT/ViT.

### Combined Training Loss

```python
loss_cls = criterion(outputs, labels)                    # Hard label CE

reward   = (pred == labels).float()                      # 1 if correct, 0 if wrong
loss_rl  = -(log_prob * reward).mean()                   # REINFORCE

loss = loss_cls + 0.01 * loss_rl                         # Combined objective
```

### MAVIS ADV Training Results

| Epoch | Loss | Train Accuracy |
|---|---|---|
| 1 | 1502.22 | 26.02% |
| 5 | 1075.43 | 48.87% |
| 10 | 910.11 | 58.42% |
| 15 | 812.68 | 63.08% |
| **20** | **742.19** | **66.48%** |

**Meta-test accuracy: 66.49%**

---

## 📊 Results Summary

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Architecture</th>
      <th>Epochs</th>
      <th>Test Accuracy</th>
      <th>Key Feature</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>SimpleCNN</td>
      <td>2-layer CNN</td>
      <td>200</td>
      <td>74.39%</td>
      <td>Baseline</td>
    </tr>
    <tr>
      <td>MAVIS v1</td>
      <td>Multi-backbone + Gating + Attn</td>
      <td>20</td>
      <td>~75%</td>
      <td>MoE + Attention Fusion</td>
    </tr>
    <tr>
      <td><strong>MAVIS v1 + Distill</strong></td>
      <td>MAVIS v1 + ResNet18 Teacher</td>
      <td>20+30</td>
      <td><strong>78.58%</strong></td>
      <td>KL Divergence Soft Labels</td>
    </tr>
    <tr>
      <td>MAVIS ADV</td>
      <td>Multi-Res + RL + TopK + Transformer</td>
      <td>20</td>
      <td>66.49%</td>
      <td>Most Complex Architecture</td>
    </tr>
  </tbody>
</table>

---

## 📦 Dataset

**CIFAR-10** — 60,000 color images across 10 classes.

| Property | Value |
|---|---|
| Classes | 10 (plane, car, bird, cat, deer, dog, frog, horse, ship, truck) |
| Train images | 50,000 |
| Test images | 10,000 |
| Image size | 32 × 32 × 3 |
| Source | Manual download from `data.brainchip.com` mirror |

### Data Augmentation

```python
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),      # Random crop with 4px padding
    transforms.RandomHorizontalFlip(),          # 50% horizontal flip
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),              # CIFAR-10 channel means
        (0.2023, 0.1994, 0.2010)               # CIFAR-10 channel stds
    )
])
```

---

## ⚙️ Installation

### Requirements

- Python 3.12
- CUDA-compatible GPU (Tesla T4 or better)
- ~170 MB for CIFAR-10 dataset

### Install Dependencies

```bash
pip install torch torchvision timm
```

| Package | Version | Purpose |
|---|---|---|
| `torch` | 2.10.0+cu128 | Core deep learning |
| `torchvision` | 0.25.0 | CIFAR-10 dataset, pretrained models |
| `timm` | 1.0.26 | Extended model zoo (optional) |

---

## 🚀 Usage

### Step 1 — Download CIFAR-10

```bash
wget https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-python.tar.gz
tar -xf cifar-10-python.tar.gz
```

### Step 2 — Train SimpleCNN Baseline

```python
model     = SimpleCNN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

for epoch in range(200):
    model.train()
    for images, labels in trainloader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
```

### Step 3 — Train MAVIS v1

```python
model     = MAVIS().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

for epoch in range(20):
    model.train()
    for images, labels in trainloader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
```

### Step 4 — Knowledge Distillation

```python
# Train teacher
teacher_model = models.resnet18(pretrained=True)
teacher_model.conv1  = nn.Conv2d(3, 64, 3, stride=1, padding=1)
teacher_model.maxpool = nn.Identity()
teacher_model.fc     = nn.Linear(512, 10)

# Train teacher for 10 epochs, then freeze
teacher_model.eval()
for p in teacher_model.parameters():
    p.requires_grad = False

# Distill into MAVIS
for epoch in range(30):
    for images, labels in trainloader:
        with torch.no_grad():
            teacher_logits = teacher_model(images.to(device))
        student_logits = model(images.to(device))
        loss = distillation_loss(student_logits, teacher_logits, labels.to(device), T=4.0, alpha=0.7)
        loss.backward()
        optimizer.step()
```

### Step 5 — Train MAVIS ADV

```python
model     = MAVIS_ADV().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

for epoch in range(20):
    model.train()
    for images, labels in trainloader:
        images, labels = images.to(device), labels.to(device)
        outputs, log_prob = model(images)

        loss_cls = criterion(outputs, labels)
        reward   = (outputs.argmax(1) == labels).float()
        loss_rl  = -(log_prob * reward).mean()
        loss     = loss_cls + 0.01 * loss_rl

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

### Step 6 — Evaluate

```python
model.eval()
correct = total = 0

with torch.no_grad():
    for images, labels in testloader:
        images, labels = images.to(device), labels.to(device)
        outputs, _ = model(images)   # MAVIS ADV returns (logits, log_prob)
        _, pred = torch.max(outputs, 1)
        total   += labels.size(0)
        correct += (pred == labels).sum().item()

print(f"Accuracy: {100*correct/total:.2f}%")
```

---

## 📁 Project Structure

```
mavis/
│
├── 📓 MAVIS.ipynb                  # Main experiment notebook
├── 📄 README.md                    # This file
│
├── 📁 cifar-10-batches-py/         # CIFAR-10 dataset (extracted)
│   ├── data_batch_1
│   ├── data_batch_2
│   ├── data_batch_3
│   ├── data_batch_4
│   ├── data_batch_5
│   └── test_batch
│
└── Architecture Components:
    ├── SimpleCNN          — 2-layer baseline
    ├── MultiBackbone      — 3 parallel CNN experts (MAVIS v1)
    ├── GatingNetwork      — Soft routing (MAVIS v1)
    ├── AttentionFusion    — Projection + attention weighting (MAVIS v1)
    ├── MAVIS              — Full v1 model
    ├── distillation_loss  — KL + CE combined loss
    ├── MultiRes           — Multi-resolution preprocessing (MAVIS ADV)
    ├── Expert             — Shared expert architecture (MAVIS ADV)
    ├── RLGating           — REINFORCE-based dynamic routing (MAVIS ADV)
    ├── TopKRouter         — Sparse top-2 routing (MAVIS ADV)
    ├── TransformerFusion  — CLS token + multi-head attention (MAVIS ADV)
    └── MAVIS_ADV          — Full advanced model
```

---

## 💡 Key Insights

### ✅ Knowledge Distillation Provides the Largest Accuracy Gain

The jump from 74.39% (SimpleCNN baseline) to 78.58% (MAVIS + distillation) represents the clearest win in this experiment. The ResNet18 teacher — with a final training loss of 0.2034 — provides rich soft probability distributions that transfer inter-class similarity knowledge to the smaller MAVIS student. This demonstrates that architecture complexity alone (MAVIS v1 MoE) provides smaller gains than learning from a stronger teacher.

### 🔄 More Complex Architecture ≠ Higher Accuracy

MAVIS ADV, despite being the most sophisticated system (multi-resolution + RL gating + TopK routing + Transformer fusion), achieves only 66.49% — lower than the SimpleCNN baseline. This underscores a fundamental ML principle: **complexity must be matched with data scale and training budget**. CIFAR-10 with 50K images and 20 epochs is insufficient to train all these modules stably.

### 🤖 RL Gating Introduces Optimization Instability

The RL loss scale (~1500 in epoch 1) is orders of magnitude larger than a typical CE loss, causing unstable early training. Careful weighting (`0.01 * loss_rl`) mitigates this but does not fully resolve it. In production MoE systems (e.g., Switch Transformer, Mixtral), auxiliary load-balancing losses are used instead of RL, making training far more stable.

### 🔭 Multi-Resolution Processing is a Powerful Inductive Bias

Processing the same image at 16×16, 32×32, and 64×64 gives each expert a different view — coarse global context vs. fine-grained local details. This idea is central to image pyramids in classical computer vision and modern multi-scale feature extractors (FPN, EfficientDet). However, upsampling to 64×64 from 32×32 introduces no new information — downsampling to 16×16 is genuinely information-reducing.

### 🎓 The CLS Token is a Powerful Aggregation Mechanism

The Transformer fusion with a learnable CLS token allows the model to learn how to attend across all three expert outputs in a data-driven way. This is superior to simple averaging or fixed weighted-sum because the attention weights are conditioned on the actual feature content of all three experts simultaneously.

---

## 📚 References

- [ResNet: Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) — He et al. (2016)
- [Knowledge Distillation](https://arxiv.org/abs/1503.02531) — Hinton et al. (2015)
- [Mixture of Experts (Sparse MoE)](https://arxiv.org/abs/1701.06538) — Shazeer et al. (2017)
- [Switch Transformer](https://arxiv.org/abs/2101.03961) — Fedus et al. (2021)
- [REINFORCE: Policy Gradient Methods](http://incompleteideas.net/williams-simple-statistical-1992.pdf) — Williams (1992)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Vaswani et al. (2017)
- [An Image is Worth 16×16 Words (ViT)](https://arxiv.org/abs/2010.11929) — Dosovitskiy et al. (2021)
- [CIFAR-10 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html) — Krizhevsky et al.

---

<div align="center">

<p>Built with ❤️ using <strong>PyTorch</strong> · <strong>torchvision</strong> · <strong>timm</strong> · <strong>Google Colab T4</strong></p>

</div>