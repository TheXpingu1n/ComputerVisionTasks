import os
import re
import glob
import copy
import random
import av
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights


# ==============================================================================
# 1. Pre-processing & Configuration
# ==============================================================================
def seed_everything(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


CONFIG = {
    "dataset_root": 'Assignment2Dataset/', #used /kaggle/input/datasets/azadmohammed/cv-motion-estimation-dataset-flownet-assignment/ instead  of Assignment2Dataset/ on kaggle (Assignment2Dataset/ is a relative path)
    "cache_dir": "flow_cache_v3/", #relative path
    "resize_hw": (128, 128),
    "clip_len": 16,
    "batch_size": 6,
    "epochs": 80,
    "lr": 2e-3,
    "weight_decay": 1e-3,
    "seed": 42
}


# ==============================================================================
# 2. Dataset Discovery & Subject Parsing
# ==============================================================================
def discover_dataset(dataset_root: str):
    """Scan train/test folders, map class names to indices, and parse actor IDs."""
    # Handle optional nested folder if extracted under Assignment2Dataset/
    if not os.path.exists(os.path.join(dataset_root, "train")):
        nested_root = os.path.join(dataset_root, "Assignment2Dataset")
        if os.path.exists(os.path.join(nested_root, "train")):
            dataset_root = nested_root

    train_dir = os.path.join(dataset_root, "train")
    test_dir = os.path.join(dataset_root, "test")

    class_names = sorted([
        d for d in os.listdir(train_dir)
        if os.path.isdir(os.path.join(train_dir, d))
    ])
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(class_names)}
    idx_to_class = {idx: cls_name for cls_name, idx in class_to_idx.items()}

    train_items = []
    for cls_name in class_names:
        video_files = sorted(glob.glob(os.path.join(train_dir, cls_name, "*.avi")))
        for v_path in video_files:
            # Extract subject name prefix (e.g., "daria_jump.avi" -> "daria")
            subject = os.path.basename(v_path).split("_")[0]
            train_items.append({
                "path": v_path,
                "class_name": cls_name,
                "label": class_to_idx[cls_name],
                "subject": subject,
            })

    # Sort test videos naturally: test1.avi, test2.avi, ..., test10.avi
    test_paths = sorted(
        glob.glob(os.path.join(test_dir, "*.avi")),
        key=lambda p: int(re.search(r"\d+", os.path.basename(p)).group()),
    )

    return train_items, test_paths, idx_to_class


# ==============================================================================
# 3. Video Flow Extractor (Offline Preprocessing & Caching)
# ==============================================================================
class FullVideoFlowExtractor:
    """Extracts dense optical flow sequences using pretrained RAFT-Small and caches them to disk."""

    def __init__(self, resize_hw: tuple = (128, 128), device: torch.device = torch.device("cuda")):
        self.resize_hw = resize_hw
        self.device = device
        weights = Raft_Small_Weights.DEFAULT
        self.transforms = weights.transforms()
        self.flow_model = raft_small(weights=weights, progress=False).to(self.device).eval()

    def read_all_frames(self, video_path: str) -> torch.Tensor:
        """Decode all RGB frames from an .avi video and resize to target spatial dimensions."""
        frames = []
        with av.open(video_path) as container:
            for frame in container.decode(video=0):
                img = frame.to_ndarray(format="rgb24")
                img = cv2.resize(img, (self.resize_hw[1], self.resize_hw[0]))
                frames.append(img)
        frames_np = np.stack(frames, axis=0)
        return torch.from_numpy(frames_np).to(torch.uint8).permute(0, 3, 1, 2)

    @torch.no_grad()
    def compute_flow_sequence(self, frames_tensor: torch.Tensor, chunk_size: int = 16) -> torch.Tensor:
        """Compute normalized (u, v) optical flow between consecutive frame pairs in chunks."""
        img1 = frames_tensor[:-1]
        img2 = frames_tensor[1:]
        img1, img2 = self.transforms(img1, img2)

        flows = []
        for i in range(0, len(img1), chunk_size):
            b1 = img1[i:i + chunk_size].to(self.device)
            b2 = img2[i:i + chunk_size].to(self.device)
            flow_chunk = self.flow_model(b1, b2)[-1]
            # Clamp and normalize flow vectors to [-1, 1], then store as float16 to save disk space
            flow_chunk = (torch.clamp(flow_chunk, -3.0, 3.0) / 3.0).cpu().to(torch.float16)
            flows.append(flow_chunk)

        return torch.cat(flows, dim=0)

    def cache_videos(self, video_paths: list, cache_dir: str) -> None:
        """Process and save flow tensors for all videos if not already cached."""
        os.makedirs(cache_dir, exist_ok=True)
        for video_path in video_paths:
            parent_folder = os.path.basename(os.path.dirname(video_path))
            video_stem = os.path.splitext(os.path.basename(video_path))[0]
            file_name = f"{parent_folder}_{video_stem}.pt"
            save_path = os.path.join(cache_dir, file_name)

            if os.path.exists(save_path):
                continue
            frames_tensor = self.read_all_frames(video_path)
            flow = self.compute_flow_sequence(frames_tensor)
            torch.save({"flow": flow}, save_path)


# ==============================================================================
# 4. Optical Flow Clip Dataset & Synchronized Augmentation
# ==============================================================================
class OpticalFlowClipDataset(Dataset):
    """Samples fixed-length optical flow clips, applies flow-consistent augmentations, and appends magnitude."""

    def __init__(self, cache_files: list, labels: list = None, clip_len: int = 16, is_train: bool = True):
        self.cache_files = cache_files
        self.labels = labels
        self.clip_len = clip_len
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.cache_files)

    def __getitem__(self, idx: int):
        path = self.cache_files[idx]
        flow = torch.load(path, weights_only=True)["flow"].float()  # Shape: (T, 2, H, W)
        total_frames = flow.shape[0]

        # Uniformly sample clip_len frames with small random temporal jitter during training
        indices = torch.linspace(0, max(total_frames - 1, 0), steps=self.clip_len)
        if self.is_train and total_frames > self.clip_len:
            shift = torch.randint(-1, 2, (self.clip_len,)).float()
            indices = torch.clamp(indices + shift, 0, total_frames - 1)

        clip = flow[indices.long()].permute(1, 0, 2, 3).contiguous()  # Shape: (2, 16, H, W)

        # Synchronized augmentation: horizontal flip negates horizontal flow (u)
        if self.is_train:
            if torch.rand(1).item() < 0.5:
                clip = torch.flip(clip, dims=[3])
                clip[0] = -clip[0]
            clip = clip + torch.randn_like(clip) * 0.005

        # Append flow magnitude channel sqrt(u^2 + v^2) -> Shape: (3, 16, H, W)
        mag = torch.sqrt(clip[0:1] ** 2 + clip[1:2] ** 2 + 1e-6)
        clip = torch.cat([clip, mag], dim=0)

        if self.labels is not None:
            return clip, torch.tensor(self.labels[idx], dtype=torch.long)

        video_name = os.path.basename(path).replace("test_", "").replace(".pt", ".avi")
        return clip, video_name


# ==============================================================================
# 5. Model Architecture (CompactFlow3DCNN — Trained from Scratch)
# ==============================================================================
class Conv3DBlock(nn.Module):
    """3D convolutional block: Conv3d -> BatchNorm3d -> GELU -> MaxPool3d."""

    def __init__(self, in_ch: int, out_ch: int, pool_kernel: tuple):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels=in_ch, out_channels=out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.GELU(),
            nn.MaxPool3d(kernel_size=pool_kernel),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ClassificationHead(nn.Module):
    """Spatiotemporal adaptive max pooling followed by dropout and linear classifier."""

    def __init__(self, in_features: int = 256, num_classes: int = 6, dropout_p: float = 0.3):
        super().__init__()
        self.head = nn.Sequential(
            nn.AdaptiveMaxPool3d((2, 2, 2)),
            nn.Flatten(),
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features=in_features, out_features=num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class CompactFlow3DCNN(nn.Module):
    """Lightweight 3-stage 3D CNN trained from scratch on 3-channel optical flow clips."""

    def __init__(self, num_classes: int = 6, dropout_p: float = 0.3):
        super().__init__()
        self.stage_1 = Conv3DBlock(in_ch=3, out_ch=8, pool_kernel=(1, 2, 2))
        self.stage_2 = Conv3DBlock(in_ch=8, out_ch=16, pool_kernel=(2, 2, 2))
        self.stage_3 = Conv3DBlock(in_ch=16, out_ch=32, pool_kernel=(2, 2, 2))
        self.head = ClassificationHead(in_features=32 * 2 * 2 * 2, num_classes=num_classes, dropout_p=dropout_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_1 = self.stage_1(x)
        out_2 = self.stage_2(out_1)
        out_3 = self.stage_3(out_2)
        return self.head(out_3)


# ==============================================================================
# 6. Training & Evaluation Utilities
# ==============================================================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    """Run one training epoch and return average loss and accuracy."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for clips, labels in loader:
        clips, labels = clips.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(clips)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * clips.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += clips.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate model using horizontal-flip Test-Time Augmentation (TTA)."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for clips, labels in loader:
        clips, labels = clips.to(device), labels.to(device)

        # Average logits across original and horizontally flipped clips
        flipped = torch.flip(clips, dims=[4])
        flipped[:, 0] = -flipped[:, 0]
        logits = 0.5 * (model(clips) + model(flipped))

        loss = criterion(logits, labels)
        total_loss += loss.item() * clips.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += clips.size(0)

    return total_loss / total, correct / total


# ==============================================================================
# 7. Test Set Inference (6-Fold Ensemble + TTA)
# ==============================================================================
@torch.no_grad()
def predict_test_videos(models: list, test_loader: DataLoader, idx_to_class: dict, device):
    """Predict action labels for test videos by ensembling all 6 fold models with TTA."""
    for m in models:
        m.eval()

    results = []
    for clips, video_names in test_loader:
        clips = clips.to(device)
        flipped = torch.flip(clips, dims=[4])
        flipped[:, 0] = -flipped[:, 0]

        probs_sum = torch.zeros((clips.size(0), len(idx_to_class)), device=device)
        for m in models:
            probs_sum += torch.softmax(m(clips), dim=1) + torch.softmax(m(flipped), dim=1)

        avg_probs = probs_sum / (2 * len(models))
        preds = avg_probs.argmax(dim=1).cpu().tolist()

        for name, pred_idx in zip(video_names, preds):
            results.append((name, idx_to_class[pred_idx]))

    results.sort(key=lambda x: int(os.path.splitext(x[0])[0].replace("test", "")))

    print("\n--- Test Predictions (6-Fold Ensemble) ---")
    for name, label in results:
        print(f"{name} -> {label}")

    return results


# ==============================================================================
# Main Execution Pipeline
# ==============================================================================
def main():
    seed_everything(CONFIG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Discover dataset and parse subjects
    train_items, test_paths, idx_to_class = discover_dataset(CONFIG["dataset_root"])
    subjects = sorted(list({item["subject"] for item in train_items}))
    print(f"Classes ({len(idx_to_class)}): {idx_to_class}")
    print(f"Train videos: {len(train_items)} | Subjects ({len(subjects)}): {subjects}")
    print(f"Test videos ({len(test_paths)}): {[os.path.basename(p) for p in test_paths]}")

    # 2. Extract and cache optical flow sequences
    extractor = FullVideoFlowExtractor(resize_hw=CONFIG["resize_hw"], device=device)
    extractor.cache_videos([item["path"] for item in train_items], CONFIG["cache_dir"])
    extractor.cache_videos(test_paths, CONFIG["cache_dir"])
    print("Cached files:", len(os.listdir(CONFIG["cache_dir"])))

    # 3. Sanity check on CompactFlow3DCNN
    dummy_x = torch.randn(4, 3, CONFIG["clip_len"], *CONFIG["resize_hw"])
    dummy_model = CompactFlow3DCNN(num_classes=len(idx_to_class))
    dummy_out = dummy_model(dummy_x)
    print("Output shape:", dummy_out.shape)
    print("Total parameters:", sum(p.numel() for p in dummy_model.parameters()))

    # 4. 6-Fold Leave-One-Subject-Out (LOSO) cross-validation
    fold_models = []
    fold_best_accs = []
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    for fold_idx, val_subject in enumerate(subjects):
        tr_items = [x for x in train_items if x["subject"] != val_subject]
        va_items = [x for x in train_items if x["subject"] == val_subject]

        tr_files = [
            os.path.join(CONFIG["cache_dir"], f"{x['class_name']}_{os.path.splitext(os.path.basename(x['path']))[0]}.pt")
            for x in tr_items
        ]
        tr_labels = [x["label"] for x in tr_items]

        va_files = [
            os.path.join(CONFIG["cache_dir"], f"{x['class_name']}_{os.path.splitext(os.path.basename(x['path']))[0]}.pt")
            for x in va_items
        ]
        va_labels = [x["label"] for x in va_items]

        train_ds = OpticalFlowClipDataset(tr_files, tr_labels, clip_len=CONFIG["clip_len"], is_train=True)
        val_ds = OpticalFlowClipDataset(va_files, va_labels, clip_len=CONFIG["clip_len"], is_train=False)

        train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=len(val_ds), shuffle=False)

        seed_everything(CONFIG["seed"] + fold_idx)
        model = CompactFlow3DCNN(num_classes=len(idx_to_class)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["epochs"])

        best_acc = -1.0
        best_loss = float("inf")
        best_state = None

        print(f"\n=== Fold {fold_idx + 1}/6 | Validation Subject: {val_subject} ===")
        for epoch in range(1, CONFIG["epochs"] + 1):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)
            scheduler.step()

            if (val_acc > best_acc) or (val_acc == best_acc and val_loss < best_loss):
                best_acc = val_acc
                best_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())

            if epoch == 1 or epoch % 5 == 0 or epoch == CONFIG["epochs"]:
                print(
                    f"Epoch [{epoch:02d}/{CONFIG['epochs']:02d}] | "
                    f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                    f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
                )

        model.load_state_dict(best_state)
        fold_models.append(model)
        fold_best_accs.append(best_acc)
        print(f"--> Fold {fold_idx + 1} ({val_subject}) Best Val Acc: {best_acc:.4f}")

    print(f"\nMean 6-Fold LOSO Validation Accuracy: {np.mean(fold_best_accs):.4f}")

    # 5. Predict test set videos
    test_cache_files = [
        os.path.join(CONFIG["cache_dir"], f"test_{os.path.splitext(os.path.basename(p))[0]}.pt")
        for p in test_paths
    ]
    test_ds = OpticalFlowClipDataset(test_cache_files, labels=None, clip_len=CONFIG["clip_len"], is_train=False)
    test_loader = DataLoader(test_ds, batch_size=len(test_ds), shuffle=False)

    predict_test_videos(fold_models, test_loader, idx_to_class, device)


if __name__ == "__main__":
    main()
