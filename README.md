# Computer Vision Assignments

Repository for two individual computer vision assignments submitted with source code, datasets, and result reports.

## Assignments

| Assignment | Technique | Main files |
|---|---|---|
| [Assignment 1: Gaussian/Road Segmentation](./Gaussian%20Distribution%20Assignment) | Gaussian Naive Bayes pixel classification | [Python source](./Gaussian%20Distribution%20Assignment/2023170080.py), [result PDF](./Gaussian%20Distribution%20Assignment/2023170080.pdf) |
| [Assignment 2: Video Classification](./FlowNet%20Assignment) | RAFT-Small optical flow + 3D CNN | [Python source](./FlowNet%20Assignment/2023170080.py), [Jupyter notebook](./FlowNet%20Assignment/2023170080.ipynb), [report PDF](./FlowNet%20Assignment/2023170080.pdf) |

## Assignment 1: Road Segmentation

The first assignment segments road images into five classes using a hand-implemented Gaussian Naive Bayes classifier:

1. Road surface
2. Markings
3. Road signs
4. Cars
5. Background

Training pixels and masks are mapped to class labels, class priors and feature statistics are calculated, and test images are classified pixel by pixel. The final PDF contains each test image beside its binary road segmentation output.

### Files

- `2023170080.py` - required standalone implementation
- `2023170080.pdf` - test images with segmentation results
- `Assignment1Description.pdf` - original assignment specification
- `train/` - training images and masks
- `test/` - test images
- `Skin_NonSkin.txt`, `bayes.py`, `bayesBuiltin.py` - supporting skin-detection exercises
- `Lab4.pptx` - laboratory material

### Run

Run the script from inside its assignment folder:

```bash
cd "Gaussian Distribution Assignment"
python3 2023170080.py
```

The script reads `train/` and `test/` and writes `2023170080.pdf`.

## Assignment 2: Video Classification

The second assignment classifies human action videos from optical flow. It uses a pretrained RAFT-Small model only for optical flow estimation, while the 3D CNN is trained from scratch.

- Decodes and resizes AVI videos
- Extracts dense horizontal/vertical optical flow
- Caches flow tensors to avoid repeated preprocessing
- Samples 16-frame clips
- Uses synchronized flip/noise augmentation
- Adds optical-flow magnitude as a third channel
- Trains a lightweight `CompactFlow3DCNN`
- Uses six-fold leave-one-subject-out validation
- Combines all folds with test-time augmentation for final predictions

Classes: `jump`, `jumpInplace`, `jumpingjack`, `run`, `skip`, `walk`.

### Files

- `2023170080.py` - standalone training and inference implementation
- `2023170080.ipynb` - notebook with saved outputs
- `2023170080.pdf` - assignment report
- `Assignment2Description.pdf` - original assignment specification
- `Assignment2Dataset.zip` - compressed source dataset
- `Assignment2Dataset/` - extracted train and test videos

### Run

Run the script from inside its assignment folder:

```bash
cd "FlowNet Assignment"
python3 2023170080.py
```

The default configuration uses CUDA when available and saves extracted flow tensors under `flow_cache_v3/`.

## Environment

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

For GPU acceleration, install a PyTorch build compatible with the installed CUDA driver. CPU execution is supported for both assignments, although FlowNet training and flow extraction are slower on CPU.

## Repository Structure

```text
.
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

The video classification pipeline fixes random seeds for Python, NumPy, and PyTorch. It uses deterministic subject-based cross-validation and stores optical-flow caches locally, so preprocessing does not need to be repeated if the cache is retained.

## Notes

- The assignment source folders remain in their original names for compatibility with the submitted datasets.
- Generated cache folders, virtual environments, Python bytecode, and common notebook checkpoints are excluded by `.gitignore`.
- These materials are for academic study. Follow the course rules and your institution's policy on sharing submitted coursework.
