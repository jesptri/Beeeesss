"""Model analysis: per-class F1, training curves, Grad-CAM, and test-set analysis.

Expected directory layout
--------------------------
  models/
    experiment_a/
      best_model.pth
      checkpoint_epoch5.pth
      checkpoint_epoch10.pth
    experiment_b/
      best_model.pth
      ...

Falls back to a flat ``models/*.pth`` layout (treated as a single experiment).

Usage
-----
    uv run python src/analyze_models.py
    uv run python src/analyze_models.py --models_dir models/ --data_dir data_balanced/ --output_dir fig/analysis/
    uv run python src/analyze_models.py --gradcam_classes 0 5 12 --gradcam_samples 3

What it produces
----------------
  fig/analysis/
    training_curves.png              – train/val loss + macro-F1 per epoch (one line per experiment)
    per_class_f1_heatmap.png         – F1 per class × experiment (best checkpoint each)
    per_class_f1_bars.png            – per-class F1 bars for each experiment's best checkpoint
    test_confidence.png              – confidence distribution per experiment (test set)
    test_class_distribution.png      – predicted class dist. vs training prior (test set)

  fig/analysis/<exp_name>/
    epoch_f1_heatmap.png             – per-epoch × per-class F1 within this experiment
    confusion_matrix.png             – confusion matrix (best checkpoint)
    gradcam.png                      – Grad-CAM overlay (best checkpoint)
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet50
from tqdm import tqdm

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(Path(__file__).parent))
from data_processing import get_transforms  # noqa: E402

# ── Constants ─────────────────────────────────────────────────────────────────
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────


class _ValDataset(Dataset):
    """Lightweight val-split dataset (PIL → tensor, with paths)."""

    def __init__(self, csv_path: Path, root_dir: Path, indices: list[int], image_size: int = 224):
        self.df = pd.read_csv(csv_path).reset_index(drop=True).iloc[indices]
        self.root_dir = root_dir
        self.transform = get_transforms("val", image_size)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.root_dir / row["id"]
        img = Image.open(img_path).convert("RGB")
        return self.transform(img), int(row["label"]), str(img_path)


class _TestDataset(Dataset):
    """Unlabelled test images from data_balanced/test/ (no ground-truth labels)."""

    def __init__(self, test_dir: Path, image_size: int = 224):
        self.test_dir = test_dir
        self.transform = get_transforms("val", image_size)
        self.ids = sorted(int(p.stem) for p in test_dir.glob("*.jpg"))

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> tuple[int, torch.Tensor]:
        img_id = self.ids[idx]
        img = Image.open(self.test_dir / f"{img_id}.jpg").convert("RGB")
        return img_id, self.transform(img)


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class CheckpointInfo:
    name: str           # checkpoint stem, e.g. "best_model" or "checkpoint_epoch10"
    path: Path
    model: nn.Module
    history: dict       # {"train_loss": [...], "val_loss": [...], "val_f1": [...]}
    epoch: int          # number of epochs trained
    best_val_f1: float  # best val_f1 reached during this training run


def discover_experiments(models_dir: Path) -> dict[str, list[Path]]:
    """Return {exp_name: [sorted .pth paths]} from models_dir.

    If ``models_dir`` contains subdirectories with .pth files, each subdir is
    treated as one experiment.  Otherwise the directory itself is treated as a
    single experiment named after the directory.
    """
    subdirs = sorted(d for d in models_dir.iterdir() if d.is_dir())
    exp_paths = {d.name: sorted(d.glob("*.pth")) for d in subdirs}
    exp_paths = {k: v for k, v in exp_paths.items() if v}  # drop empty dirs

    if not exp_paths:
        # Flat layout fallback
        flat = sorted(models_dir.glob("*.pth"))
        if flat:
            exp_paths = {models_dir.name: flat}

    return exp_paths


def _detect_num_classes(state_dict: dict) -> int:
    for key in ("fc.weight", "classifier.weight", "head.weight", "last_linear.weight"):
        if key in state_dict:
            return state_dict[key].shape[0]
    raise ValueError("Cannot detect num_classes from state_dict keys.")


def _build_resnet50(num_classes: int) -> nn.Module:
    model = resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_checkpoint(path: Path, device: torch.device) -> CheckpointInfo:
    """Load a .pth checkpoint, rebuild the model, and return a CheckpointInfo."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"]
    num_classes = _detect_num_classes(state)
    model = _build_resnet50(num_classes)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    history = ckpt.get("history", {})
    epoch = ckpt.get("epoch", len(history.get("train_loss", [])))
    best_val_f1 = ckpt.get("best_val_f1", max(history.get("val_f1", [0.0])))
    return CheckpointInfo(
        name=path.stem,
        path=path,
        model=model,
        history=history,
        epoch=epoch,
        best_val_f1=best_val_f1,
    )


def best_checkpoint(ckpts: list[CheckpointInfo]) -> CheckpointInfo:
    """Pick the checkpoint with the highest best_val_f1.
    Prefers 'best_model' by name if it ties."""
    return max(ckpts, key=lambda c: (c.best_val_f1, c.name == "best_model"))


# ─────────────────────────────────────────────────────────────────────────────
# Grad-CAM
# ─────────────────────────────────────────────────────────────────────────────


class GradCAM:
    """Grad-CAM for the last convolutional block of ResNet50 (layer4)."""

    def __init__(self, model: nn.Module):
        self.model = model
        self._features: torch.Tensor | None = None
        self._grads: torch.Tensor | None = None
        self._hooks: list = []

    def __enter__(self):
        target = self.model.layer4
        self._hooks.append(
            target.register_forward_hook(lambda _m, _i, o: setattr(self, "_features", o))
        )
        self._hooks.append(
            target.register_full_backward_hook(
                lambda _m, _gi, go: setattr(self, "_grads", go[0])
            )
        )
        return self

    def __exit__(self, *_):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    @torch.enable_grad()
    def compute(
        self, img_tensor: torch.Tensor, class_idx: int | None = None
    ) -> tuple[np.ndarray, int]:
        """Return (cam H×W float32 in [0,1], predicted_class_idx).

        Args:
            img_tensor: [1, C, H, W] on the model's device (already normalised).
            class_idx:  Class to explain. If None, uses argmax of logits.
        """
        self.model.zero_grad()
        logits = self.model(img_tensor)
        pred = int(logits.argmax(1).item())
        if class_idx is None:
            class_idx = pred
        logits[0, class_idx].backward()

        # Global-average-pool the gradients, then weight the feature maps
        weights = self._grads.mean(dim=(2, 3), keepdim=True)   # [1, C, 1, 1]
        cam = (weights * self._features).sum(dim=1, keepdim=True)  # [1, 1, H, W]
        cam = torch.relu(cam).squeeze().detach().cpu().numpy()

        lo, hi = cam.min(), cam.max()
        cam = (cam - lo) / (hi - lo + 1e-8)
        return cam, pred


def _overlay_cam(
    img_path: str, cam: np.ndarray, alpha: float = 0.45
) -> np.ndarray:
    """Blend a Grad-CAM heatmap onto the original image (BGR numpy uint8)."""
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    cam_up = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
    heatmap = cv2.applyColorMap((cam_up * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    blend = (alpha * heatmap + (1 - alpha) * img).astype(np.uint8)
    return blend


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation helpers
# ─────────────────────────────────────────────────────────────────────────────


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[int], list[int], list[str]]:
    """Run inference, return (all_labels, all_preds, all_paths)."""
    all_labels, all_preds, all_paths = [], [], []
    for images, labels, paths in tqdm(loader, desc="  eval", leave=False):
        images = images.to(device)
        logits = model(images)
        all_labels.extend(labels.tolist())
        all_preds.extend(logits.argmax(1).cpu().tolist())
        all_paths.extend(paths)
    return all_labels, all_preds, all_paths


def per_class_f1(labels: list[int], preds: list[int], num_classes: int) -> np.ndarray:
    return f1_score(labels, preds, average=None, labels=list(range(num_classes)), zero_division=0)


# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────


def plot_training_curves(
    histories: dict[str, dict],
    out_path: Path,
) -> None:
    """Plot train_loss / val_loss / val_f1 for all models on shared axes."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(histories)))

    for (name, hist), color in zip(sorted(histories.items()), colors):
        epochs = range(1, len(hist.get("train_loss", [])) + 1)
        if not epochs:
            continue
        if "train_loss" in hist:
            axes[0].plot(epochs, hist["train_loss"], color=color, label=name, linewidth=1.5)
        if "val_loss" in hist:
            axes[1].plot(epochs, hist["val_loss"], color=color, label=name, linewidth=1.5)
        if "val_f1" in hist:
            axes[2].plot(
                range(1, len(hist["val_f1"]) + 1),
                hist["val_f1"],
                color=color,
                label=name,
                linewidth=1.5,
            )

    for ax, title in zip(axes, ["Train Loss", "Val Loss", "Val Macro-F1"]):
        ax.set_xlabel("Epoch")
        ax.set_title(title)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Training curves — all models", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_per_class_f1_heatmap(
    f1_matrix: np.ndarray,
    model_names: list[str],
    class_names: list[str],
    out_path: Path,
) -> None:
    """Heatmap: rows = models, columns = classes."""
    fig, ax = plt.subplots(figsize=(max(16, len(class_names) * 0.4), max(4, len(model_names) * 0.8)))
    sns.heatmap(
        f1_matrix,
        ax=ax,
        xticklabels=class_names,
        yticklabels=model_names,
        cmap="RdYlGn",
        vmin=0,
        vmax=1,
        annot=len(class_names) <= 20,
        fmt=".2f",
        linewidths=0.3,
        cbar_kws={"label": "F1 score"},
    )
    ax.set_title("Per-class F1 score — all models")
    ax.set_xlabel("Class")
    ax.set_ylabel("Model")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_per_class_f1_bars(
    f1_matrix: np.ndarray,
    model_names: list[str],
    class_names: list[str],
    out_dir: Path,
) -> None:
    """One bar chart per model showing per-class F1, sorted by score."""
    x = np.arange(len(class_names))
    n = len(model_names)
    ncols = min(2, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 12, nrows * 5), squeeze=False)

    for i, (name, f1_row) in enumerate(zip(model_names, f1_matrix)):
        ax = axes[i // ncols][i % ncols]
        order = np.argsort(f1_row)
        colors = plt.cm.RdYlGn(f1_row[order])
        ax.bar(x, f1_row[order], color=colors)
        ax.set_xticks(x)
        ax.set_xticklabels([class_names[o] for o in order], rotation=60, ha="right", fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("F1")
        ax.set_title(f"{name}  (macro={f1_row.mean():.3f})")
        ax.grid(axis="y", alpha=0.3)
        ax.axhline(f1_row.mean(), color="navy", linewidth=1, linestyle="--", label="macro avg")
        ax.legend(fontsize=8)

    # Hide unused subplots
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)

    fig.suptitle("Per-class F1 (sorted ascending) — all models", fontsize=13)
    fig.tight_layout()
    out_path = out_dir / "per_class_f1_bars.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_confusion_matrix(
    labels: list[int],
    preds: list[int],
    class_names: list[str],
    model_name: str,
    out_path: Path,
) -> None:
    cm = confusion_matrix(labels, preds, normalize="true")
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        cm,
        ax=ax,
        xticklabels=class_names,
        yticklabels=class_names,
        cmap="Blues",
        vmin=0,
        vmax=1,
        annot=len(class_names) <= 15,
        fmt=".2f",
        linewidths=0.2,
        cbar_kws={"label": "Fraction"},
    )
    ax.set_title(f"Confusion matrix (normalised) — {model_name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_gradcam(
    models: dict[str, nn.Module],
    sample_paths: list[str],
    sample_labels: list[int],
    class_names: list[str],
    out_path: Path,
    device: torch.device,
    image_size: int = 224,
) -> None:
    """Grid: rows = models, columns = samples. Each cell: [original | CAM]."""
    transform = get_transforms("val", image_size)
    n_models = len(models)
    n_samples = len(sample_paths)

    # 2 sub-cols per sample (original + CAM overlay)
    fig, axes = plt.subplots(
        n_models, n_samples * 2,
        figsize=(n_samples * 5, n_models * 3),
        squeeze=False,
    )

    for row_i, (model_name, model) in enumerate(models.items()):
        with GradCAM(model) as cam_fn:
            for col_i, (img_path, true_label) in enumerate(zip(sample_paths, sample_labels)):
                # Load & transform
                pil_img = Image.open(img_path).convert("RGB")
                tensor = transform(pil_img).unsqueeze(0).to(device)

                cam_map, pred_label = cam_fn.compute(tensor)

                # Original image (denormalise)
                orig = tensor.squeeze(0).cpu().permute(1, 2, 0).numpy()
                orig = orig * IMAGENET_STD + IMAGENET_MEAN
                orig = np.clip(orig, 0, 1)

                # Overlay
                overlay = _overlay_cam(img_path, cam_map)

                ax_orig = axes[row_i][col_i * 2]
                ax_cam = axes[row_i][col_i * 2 + 1]

                ax_orig.imshow(orig)
                ax_orig.set_title(
                    f"True: {class_names[true_label][:15]}", fontsize=6, pad=2
                )
                ax_orig.axis("off")

                correct = "✓" if pred_label == true_label else "✗"
                ax_cam.imshow(overlay)
                ax_cam.set_title(
                    f"Pred: {class_names[pred_label][:15]} {correct}", fontsize=6, pad=2
                )
                ax_cam.axis("off")

        # Model name label on the left
        axes[row_i][0].set_ylabel(model_name, fontsize=8, labelpad=4)

    fig.suptitle("Grad-CAM visualisations (original | activation map)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_epoch_f1_heatmap(
    epoch_f1_matrix: np.ndarray,
    epoch_labels: list[str],
    class_names: list[str],
    exp_name: str,
    out_path: Path,
) -> None:
    """Heatmap: rows = checkpoints (epochs), columns = classes, for one experiment."""
    fig, ax = plt.subplots(
        figsize=(max(16, len(class_names) * 0.4), max(3, len(epoch_labels) * 0.6))
    )
    sns.heatmap(
        epoch_f1_matrix,
        ax=ax,
        xticklabels=class_names,
        yticklabels=epoch_labels,
        cmap="RdYlGn",
        vmin=0,
        vmax=1,
        annot=len(class_names) <= 20,
        fmt=".2f",
        linewidths=0.3,
        cbar_kws={"label": "F1 score"},
    )
    ax.set_title(f"Per-class F1 per epoch — {exp_name}")
    ax.set_xlabel("Class")
    ax.set_ylabel("Checkpoint")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Test-set analysis
# ─────────────────────────────────────────────────────────────────────────────


@torch.no_grad()
def run_test_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (max_softmax_scores [N], predicted_classes [N]) on the test set."""
    all_confs: list[float] = []
    all_preds: list[int] = []
    for _, images in tqdm(loader, desc="  test inference", leave=False):
        images = images.to(device)
        probs = torch.softmax(model(images), dim=1)
        confs, preds = probs.max(dim=1)
        all_confs.extend(confs.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())
    return np.array(all_confs), np.array(all_preds)


def plot_test_confidence(
    confidences: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Overlaid KDE + rug of max-softmax confidence distributions (one curve per model)."""
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(confidences)))

    for (name, confs), color in zip(sorted(confidences.items()), colors):
        ax.hist(confs, bins=50, alpha=0.35, color=color, density=True)
        # Smooth KDE line
        from scipy.stats import gaussian_kde  # local import – optional dep

        kde = gaussian_kde(confs, bw_method=0.1)
        xs = np.linspace(0, 1, 300)
        ax.plot(xs, kde(xs), color=color, linewidth=2, label=f"{name}  (mean={confs.mean():.3f})")

    ax.set_xlabel("Max softmax confidence")
    ax.set_ylabel("Density")
    ax.set_title("Test-set prediction confidence distribution")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_test_class_distribution(
    predictions: dict[str, np.ndarray],
    train_labels: list[int],
    class_names: list[str],
    out_path: Path,
    orig_labels: list[int] | None = None,
) -> None:
    """Bar chart: predicted class counts on test set vs training prior, per model.

    If ``orig_labels`` is provided (labels from the raw, unbalanced dataset),
    the original class distribution is rendered as light gray bars in the
    background of every subplot for reference.
    """
    num_classes = len(class_names)
    model_names = sorted(predictions.keys())
    n_models = len(model_names)

    # Training class distribution (normalised) — from the (balanced) training set
    train_counts = np.bincount(train_labels, minlength=num_classes).astype(float)
    train_freq = train_counts / train_counts.sum()

    # Original (unbalanced) dataset distribution
    orig_freq: np.ndarray | None = None
    if orig_labels is not None:
        orig_counts = np.bincount(orig_labels, minlength=num_classes).astype(float)
        orig_freq = orig_counts / orig_counts.sum()

    # One subplot per model + 1 for the training prior
    ncols = min(3, n_models + 1)
    nrows = ((n_models + 1) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 8, nrows * 4), squeeze=False)

    x = np.arange(num_classes)
    short_names = [n.split()[-1][:12] for n in class_names]  # abbreviate for readability

    def _bar(ax: plt.Axes, freqs: np.ndarray, title: str, color: str) -> None:
        # Original dataset in the background (drawn first so it sits behind)
        if orig_freq is not None:
            ax.bar(x, orig_freq, color="lightgray", alpha=0.7, zorder=0, label="original dataset")
        ax.bar(x, freqs, color=color, alpha=0.8, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels(short_names, rotation=60, ha="right", fontsize=6)
        ax.set_ylabel("Frequency")
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.3, zorder=2)
        if orig_freq is not None:
            ax.legend(fontsize=7)

    # Training prior (first panel)
    _bar(axes[0][0], train_freq, "Training prior", "steelblue")

    colors = plt.cm.tab10(np.linspace(0, 1, n_models))
    for i, (name, color) in enumerate(zip(model_names, colors)):
        preds = predictions[name]
        pred_counts = np.bincount(preds, minlength=num_classes).astype(float)
        pred_freq = pred_counts / pred_counts.sum()
        ax = axes[(i + 1) // ncols][(i + 1) % ncols]
        _bar(ax, pred_freq, f"{name}  (test preds)", color)
        # Overlay the training prior as a step line for easy comparison
        ax.step(x, train_freq, where="mid", color="steelblue", linewidth=1.2,
                linestyle="--", label="train prior")
        ax.legend(fontsize=7)

    # Hide unused subplots
    total_panels = n_models + 1
    for j in range(total_panels, nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)

    fig.suptitle("Predicted class distribution on test set vs training prior", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyse bee-classification checkpoints.")
    p.add_argument("--models_dir", default=str(ROOT / "models"), help="Directory of .pth files")
    p.add_argument("--data_dir", default=str(ROOT / "data_balanced"), help="Balanced dataset root")
    p.add_argument("--output_dir", default=str(ROOT / "fig" / "analysis"), help="Where to save figures")
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42, help="Val-split seed (must match training)")
    p.add_argument("--val_split", type=float, default=0.15, help="Val split fraction")
    p.add_argument(
        "--gradcam_classes",
        type=int,
        nargs="+",
        default=None,
        help="Class indices for Grad-CAM (default: 6 evenly spaced)",
    )
    p.add_argument(
        "--gradcam_samples",
        type=int,
        default=3,
        help="Number of val samples per class for Grad-CAM",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    models_dir = Path(args.models_dir)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Class names ───────────────────────────────────────────────────────────
    class_map_path = ROOT / "data" / "class-mapping.txt"
    class_names = (
        class_map_path.read_text().strip().splitlines()
        if class_map_path.exists()
        else [str(i) for i in range(50)]
    )
    num_classes = len(class_names)
    print(f"Classes: {num_classes}")

    # ── Discover experiments ──────────────────────────────────────────────────
    exp_paths = discover_experiments(models_dir)
    if not exp_paths:
        print(f"No .pth files found under {models_dir}")
        return

    print(f"\nExperiments found: {list(exp_paths.keys())}")

    # ── Load all checkpoints ──────────────────────────────────────────────────
    # exp_data: exp_name -> list of CheckpointInfo sorted by epoch
    exp_data: dict[str, list[CheckpointInfo]] = {}
    for exp_name, paths in exp_paths.items():
        print(f"\n  [{exp_name}]")
        ckpts = []
        for p in paths:
            print(f"    Loading {p.name} …")
            ckpt = load_checkpoint(p, device)
            print(f"      epoch={ckpt.epoch}  best_val_f1={ckpt.best_val_f1:.4f}")
            ckpts.append(ckpt)
        # Sort by number of trained epochs so per-epoch heatmap rows are ordered
        exp_data[exp_name] = sorted(ckpts, key=lambda c: c.epoch)

    exp_names = sorted(exp_data.keys())

    # Best checkpoint per experiment (used for cross-experiment comparisons)
    best: dict[str, CheckpointInfo] = {
        exp: best_checkpoint(ckpts) for exp, ckpts in exp_data.items()
    }
    for exp, ck in best.items():
        print(f"  Best for '{exp}': {ck.name}  (val_f1={ck.best_val_f1:.4f})")

    # ── Build val loader (shared across all evaluations) ──────────────────────
    csv_path = data_dir / "train.csv"
    df = pd.read_csv(csv_path)
    labels_all = df["label"].tolist()
    _, val_idx = train_test_split(
        list(range(len(df))),
        test_size=args.val_split,
        stratify=labels_all,
        random_state=args.seed,
    )
    val_ds = _ValDataset(csv_path, data_dir, val_idx, args.image_size)
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    # ── Grad-CAM sample selection (done once, reused per experiment) ──────────
    val_df = df.iloc[val_idx].reset_index(drop=True)
    val_df["abs_path"] = val_df["id"].apply(lambda p: str(data_dir / p))
    if args.gradcam_classes is None:
        gradcam_classes = np.linspace(0, num_classes - 1, min(6, num_classes), dtype=int).tolist()
    else:
        gradcam_classes = args.gradcam_classes
    sample_paths: list[str] = []
    sample_labels: list[int] = []
    for cls in gradcam_classes:
        for _, row in val_df[val_df["label"] == cls].head(args.gradcam_samples).iterrows():
            p = row["abs_path"]
            if Path(p).exists():
                sample_paths.append(p)
                sample_labels.append(cls)

    # ── [1/5] Training curves ─────────────────────────────────────────────────
    print("\n[1/5] Training curves")
    # Use the checkpoint with the most epochs for each experiment's curve
    full_histories = {
        exp: max(ckpts, key=lambda c: c.epoch).history
        for exp, ckpts in exp_data.items()
    }
    plot_training_curves(full_histories, out_dir / "training_curves.png")

    # ── [2/5] Cross-experiment per-class F1 (best checkpoints) ───────────────
    print("\n[2/5] Cross-experiment per-class F1")
    cross_f1 = np.zeros((len(exp_names), num_classes))
    best_eval: dict[str, tuple[list, list, list]] = {}

    for i, exp in enumerate(exp_names):
        ck = best[exp]
        print(f"  Evaluating best of '{exp}' ({ck.name}) …")
        labels, preds, paths = evaluate(ck.model, val_loader, device)
        best_eval[exp] = (labels, preds, paths)
        cross_f1[i] = per_class_f1(labels, preds, num_classes)
        macro = cross_f1[i].mean()
        print(f"    macro-F1 = {macro:.4f}")
        weak = np.where(cross_f1[i] < 0.5)[0]
        if len(weak):
            print(f"    Classes with F1 < 0.5: {[class_names[c] for c in weak]}")

    plot_per_class_f1_heatmap(cross_f1, exp_names, class_names, out_dir / "per_class_f1_heatmap.png")
    plot_per_class_f1_bars(cross_f1, exp_names, class_names, out_dir)

    # ── [3/5] Per-experiment per-epoch analysis ───────────────────────────────
    print("\n[3/5] Per-experiment per-epoch analysis")
    for exp in exp_names:
        ckpts = exp_data[exp]
        exp_out = out_dir / exp
        exp_out.mkdir(parents=True, exist_ok=True)

        # -- Confusion matrix for best checkpoint --
        labels, preds, _ = best_eval[exp]
        plot_confusion_matrix(labels, preds, class_names, exp, exp_out / "confusion_matrix.png")

        # -- Per-epoch per-class F1 heatmap --
        if len(ckpts) > 1:
            print(f"  Running per-epoch F1 for '{exp}' ({len(ckpts)} checkpoints) …")
            epoch_f1 = np.zeros((len(ckpts), num_classes))
            epoch_labels = []
            for j, ck in enumerate(ckpts):
                lbl, prd, _ = evaluate(ck.model, val_loader, device)
                epoch_f1[j] = per_class_f1(lbl, prd, num_classes)
                epoch_labels.append(f"{ck.name} (macro={epoch_f1[j].mean():.3f})")
            plot_epoch_f1_heatmap(
                epoch_f1, epoch_labels, class_names, exp, exp_out / "epoch_f1_heatmap.png"
            )
        else:
            print(f"  '{exp}' has only 1 checkpoint — skipping epoch heatmap.")

        # -- Grad-CAM --
        if not sample_paths:
            print(f"  No valid Grad-CAM samples — skipping for '{exp}'.")
        else:
            print(f"  Grad-CAM for '{exp}' ({len(sample_paths)} samples) …")
            plot_gradcam(
                {exp: best[exp].model},
                sample_paths,
                sample_labels,
                class_names,
                exp_out / "gradcam.png",
                device,
                args.image_size,
            )

    # ── [4/5] (placeholder — kept for numbering consistency) ─────────────────
    # Grad-CAM is now done inside [3/5] per experiment.

    # ── [5/5] Test-set analysis ───────────────────────────────────────────────
    print("\n[5/5] Test-set analysis")
    test_dir = data_dir / "test"
    if not test_dir.exists():
        print(f"  Test directory not found ({test_dir}) – skipping.")
    else:
        test_ds = _TestDataset(test_dir, args.image_size)
        test_loader = DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
        )

        test_confidences: dict[str, np.ndarray] = {}
        test_predictions: dict[str, np.ndarray] = {}
        for exp in exp_names:
            ck = best[exp]
            print(f"  Test inference for '{exp}' ({ck.name}) …")
            confs, preds = run_test_inference(ck.model, test_loader, device)
            test_confidences[exp] = confs
            test_predictions[exp] = preds
            print(
                f"    mean confidence = {confs.mean():.3f}  "
                f"low-confidence (<0.5) = {(confs < 0.5).mean() * 100:.1f}%"
            )

        # Load original (unbalanced) dataset labels for background reference
        orig_csv = ROOT / "data" / "train.csv"
        orig_labels_all: list[int] | None = None
        if orig_csv.exists():
            orig_labels_all = pd.read_csv(orig_csv)["label"].tolist()
        else:
            print(f"  Original train.csv not found at {orig_csv} — skipping background.")

        plot_test_confidence(test_confidences, out_dir / "test_confidence.png")
        plot_test_class_distribution(
            test_predictions,
            labels_all,
            class_names,
            out_dir / "test_class_distribution.png",
            orig_labels=orig_labels_all,
        )

    print(f"\nDone. All figures saved to: {out_dir}/")


if __name__ == "__main__":
    main()
