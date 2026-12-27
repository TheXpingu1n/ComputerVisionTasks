<div align="center">

# Computer Vision Tasks

**Two practical assignments exploring classical and deep-learning approaches to computer vision**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)

</div>

This repository contains source code, datasets, notebooks, and reports for two computer vision assignments:

- **Gaussian Road Segmentation** — a from-scratch Gaussian Naive Bayes classifier for pixel-level road scene analysis.
- **Optical-Flow Action Recognition** — a RAFT-Small pipeline and lightweight 3D CNN for human action classification.

> **Academic repository:** Work is preserved for learning and reproducibility. Please follow your course policies when using submitted coursework.

## Table of Contents

- [Assignments](#assignments)
- [Assignment 1: Road Segmentation](#assignment-1-road-segmentation)
- [Assignment 2: Action Recognition](#assignment-2-action-recognition)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Reproducibility](#reproducibility)

## Assignments

| Assignment | Computer vision approach | Output | Source |
| :-- | :-- | :-- | :-- |
| **01 — Gaussian / Road Segmentation** | Gaussian Naive Bayes classification of RGB pixels | Segmentation report | [Code](./Gaussian%20Distribution%20Assignment/2023170080.py) · [Report](./Gaussian%20Distribution%20Assignment/2023170080.pdf) |
| **02 — Optical-Flow Action Recognition** | RAFT-Small flow + lightweight 3D CNN | Test predictions and cross-validation | [Code](./FlowNet%20Assignment/2023170080.py) · [Notebook](./FlowNet%20Assignment/2023170080.ipynb) · [Report](./FlowNet%20Assignment/2023170080.pdf) |

---

## Assignment 1: Road Segmentation

### Overview

The first assignment uses **Gaussian Naive Bayes** to classify road-scene pixels into five categories:

| Class | Label |
| :--: | :-- |
| 1 | Road surface |
| 2 | Markings |
| 3 | Road signs |
| 4 | Cars |
| 5 | Background |

The implementation samples RGB pixel values from 31 training masks, calculates class priors and per-channel Gaussian statistics, and assigns every test pixel to the class with the highest posterior probability.

### Pipeline

```text
Training images + masks
          │
          ▼
RGB pixel sampling
          │
          ▼
Class priors + means + variances
          │
          ▼
Gaussian Naive Bayes prediction
          │
          ▼
Road / non-road PDF output
```

### Run

```bash
cd "Gaussian Distribution Assignment"
python3 2023170080.py
```

This reads `train/images/`, `train/masks/`, and `test/`, then writes `2023170080.pdf`.

### Included Resources

- [`2023170080.py`](./Gaussian%20Distribution%20Assignment/2023170080.py) — standalone implementation
- [`2023170080.pdf`](./Gaussian%20Distribution%20Assignment/2023170080.pdf) — original segmentation results
- [`road_segmentation_results.pdf`](./Gaussian%20Distribution%20Assignment/road_segmentation_results.pdf) — duplicate/result PDF
- [`Assignment1Description.pdf`](./Gaussian%20Distribution%20Assignment/Assignment1Description.pdf) — assignment specification
- `train/` and `test/` — labeled training data and test images
- `bayes.py`, `bayesBuiltin.py` — supporting Bayes exercises
- `Skin_NonSkin.txt`, `Lab4.pptx` — additional laboratory material

---

## Assignment 2: Action Recognition

### Overview

The second assignment recognizes six human actions from AVI videos:

`jump` · `jumpInplace` · `jumpingjack` · `run` · `skip` · `walk`

It uses pretrained **RAFT-Small** only to estimate dense optical flow. The lightweight **`CompactFlow3DCNN`** is trained from scratch on 16-frame flow clips.

### Pipeline

```text
AVI video
   │
   ▼
Frame decoding + resizing
   │
   ▼
RAFT-Small optical flow
   │
   ├── Horizontal flow
   ├── Vertical flow
   └── Flow magnitude
   │
   ▼
16-frame clip dataset
   │
   ▼
CompactFlow3DCNN
   │
   ▼
6-fold LOSO ensemble + TTA
```

### Features

- Offline extraction and disk caching of optical-flow tensors
- 128 × 128 spatial resolution
- 16-frame uniformly sampled clips
- Temporal jitter, synchronized horizontal flip, and Gaussian noise
- Three-channel input: horizontal flow, vertical flow, and magnitude
- Six-fold leave-one-subject-out cross-validation
- Test-time horizontal-flip augmentation
- Ensemble prediction across all subject-held-out folds
- Fixed seeds and deterministic PyTorch settings

### Run

```bash
cd "FlowNet Assignment"
python3 2023170080.py
```

The script automatically:

1. Uses CUDA when available, with a CPU fallback.
2. Detects training and test videos.
3. Caches extracted flow sequences under `flow_cache_v3/`.
4. Trains six subject-based validation folds.
5. Prints fold accuracy and final test predictions.

To rerun interactively, open [`2023170080.ipynb`](./FlowNet%20Assignment/2023170080.ipynb).

### Included Resources

- [`2023170080.py`](./FlowNet%20Assignment/2023170080.py) — complete training and inference implementation
- [`2023170080.ipynb`](./FlowNet%20Assignment/2023170080.ipynb) — notebook with saved outputs
- [`2023170080.pdf`](./FlowNet%20Assignment/2023170080.pdf) — assignment report
- [`2023170080.docx`](./FlowNet%20Assignment/2023170080.docx) — report document
- [`Assignment2Description.pdf`](./FlowNet%20Assignment/Assignment2Description.pdf) — assignment specification
- [`Assignment2Dataset/`](./FlowNet%20Assignment/Assignment2Dataset) — training and test videos

---

## Getting Started

### Prerequisites

- Python 3.10 or newer
- `pip`
- A CUDA-enabled GPU is recommended for the flow assignment

### Setup

```bash
git clone https://github.com/TheXpingu1n/ComputerVisionTasks.git
cd ComputerVisionTasks

python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

For Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### Dependencies

| Package | Purpose |
| :-- | :-- |
| NumPy / Pandas | Numerical and tabular data handling |
| Matplotlib | Result visualization and PDF report generation |
| OpenCV | Image reading and resizing |
| PyAV | AVI video decoding |
| PyTorch / torchvision | RAFT-Small and 3D CNN training |

> Install a PyTorch build that matches the installed CUDA driver. CPU mode is supported, but RAFT flow extraction and 80-epoch cross-validation will be substantially slower.

## Repository Structure

```text
ComputerVisionTasks/
├── README.md
├── requirements.txt
├── .gitignore
├── Gaussian Distribution Assignment/
│   ├── 2023170080.py
│   ├── 2023170080.pdf
│   ├── Assignment1Description.pdf
│   ├── train/
│   └── test/
└── FlowNet Assignment/
    ├── 2023170080.py
    ├── 2023170080.ipynb
    ├── 2023170080.pdf
    ├── Assignment2Description.pdf
    └── Assignment2Dataset/
```

## Reproducibility

- Python, NumPy, and PyTorch seeds are fixed for the video pipeline.
- Training folds are split by subject rather than by video.
- CUDA benchmarking is disabled and cuDNN deterministic mode is enabled.
- Optical-flow tensors are reused from `flow_cache_v3/` after the first extraction.
- Virtual environments, caches, bytecode, and notebook checkpoints are excluded through `.gitignore`.
