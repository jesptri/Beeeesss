"""Model-agnostic trainer for the Beeeesss bee species classification task.

Usage
-----
    import yaml
    import torch.nn as nn
    from torchvision.models import resnet50, ResNet50_Weights
    from trainer import BeeTrainer

    with open("config/default.yaml") as f:
        config = yaml.safe_load(f)

    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, config["data"]["num_classes"])

    trainer = BeeTrainer(model, config)
    history = trainer.fit()
    trainer.generate_submission()
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent))
from data_processing import BeeDataset, MixUp, CutMix, get_transforms, get_weighted_sampler


# ─── Loss ─────────────────────────────────────────────────────────────────────


class FocalLoss(nn.Module):
    """Focal Loss [Lin et al., 2017] for imbalanced multi-class classification.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma:     Focusing parameter (default 2.0).  Higher → harder examples
                   get more weight.
        weight:    Per-class weight tensor (same as ``nn.CrossEntropyLoss``).
        reduction: ``"mean"`` | ``"sum"`` | ``"none"``.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: torch.Tensor | None = None,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight)
        self.reduction = reduction

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(input, target, weight=self.weight, reduction="none")
        p_t = torch.exp(-ce)
        focal = (1 - p_t) ** self.gamma * ce
        if self.reduction == "mean":
            return focal.mean()
        if self.reduction == "sum":
            return focal.sum()
        return focal


# ─── EMA ──────────────────────────────────────────────────────────────────────


class _EMA:
    """Exponential moving average of model parameters.

    After each optimizer step call ``update(model)``.  During validation /
    inference call ``copy_to(model)`` to swap in the averaged weights, then
    restore the originals afterwards.

    Args:
        model: The model whose parameters to track.
        decay: EMA decay (e.g. 0.999).  Higher → slower-moving average.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {
            n: p.data.clone() for n, p in model.named_parameters()
        }

    def update(self, model: nn.Module) -> None:
        d = self.decay
        for n, p in model.named_parameters():
            self.shadow[n].mul_(d).add_(p.data, alpha=1.0 - d)

    def copy_to(self, model: nn.Module) -> None:
        for n, p in model.named_parameters():
            p.data.copy_(self.shadow[n])

    def state_dict(self) -> dict:
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, sd: dict) -> None:
        self.decay = sd["decay"]
        self.shadow = sd["shadow"]


# ─── Internal dataset helpers ─────────────────────────────────────────────────


class _SubsetDataset(Dataset):
    """A split-aware view of a BeeDataset with its own transform.

    Applies ``transform`` at ``__getitem__`` time so that train and val
    splits can use different augmentation pipelines while sharing the
    same underlying CSV/image files.

    Exposes ``get_class_weights()`` so it can be passed directly to
    :func:`~data_processing.get_weighted_sampler`.
    """

    def __init__(self, base: BeeDataset, indices: list[int], transform):
        self.base = base
        self.indices = indices
        self.transform = transform
        sub_df = base.df.iloc[indices]
        self._has_labels = base._has_labels
        self._labels: list[int] = sub_df["label"].tolist() if self._has_labels else []
        self._class_counts: dict[int, int] = (
            sub_df["label"].value_counts().to_dict() if self._has_labels else {}
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        row = self.base.df.iloc[self.indices[idx]]
        img = Image.open(self.base.root_dir / row["id"]).convert("RGB")
        label = int(row["label"]) if self._has_labels else -1
        if self.transform is not None:
            img = self.transform(img)
        return img, label

    def get_class_weights(self) -> torch.Tensor:
        counts = pd.Series(self._labels).map(self._class_counts)
        return torch.tensor((1.0 / counts).to_numpy(), dtype=torch.float32)


class _TestDataset(Dataset):
    """Loads test images from a flat directory, sorted by numeric ID.

    Expects files named ``{id}.jpg`` (e.g. ``0.jpg``, ``1.jpg``, …).

    Args:
        test_dir:  Directory containing test images.
        transform: Transform pipeline applied to each image.
    """

    def __init__(self, test_dir: str | Path, transform):
        self.test_dir = Path(test_dir)
        self.transform = transform
        self.ids = sorted(int(p.stem) for p in self.test_dir.glob("*.jpg"))

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> tuple[int, torch.Tensor]:
        img_id = self.ids[idx]
        img = Image.open(self.test_dir / f"{img_id}.jpg").convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img_id, img


# ─── Trainer ──────────────────────────────────────────────────────────────────


class BeeTrainer:
    """Model-agnostic trainer for bee species classification.

    Wraps the full training loop (data loading, optimisation, scheduling,
    checkpointing, metric tracking) so that it can be used with any
    ``nn.Module`` that produces logits of shape ``[B, num_classes]``.

    Args:
        model:  Any :class:`torch.nn.Module` – ResNet, EfficientNet, ViT, …
        config: Nested dict loaded from a YAML config file.
                See ``config/default.yaml`` for the full schema.

    Example::

        with open("config/default.yaml") as f:
            cfg = yaml.safe_load(f)

        model = timm.create_model("efficientnet_b3", pretrained=True, num_classes=50)
        trainer = BeeTrainer(model, cfg)
        history = trainer.fit()
        trainer.generate_submission()
    """

    def __init__(self, model: nn.Module, config: dict[str, Any]):
        self.model = model
        self.cfg = config

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self._set_seed(self.cfg["training"]["seed"])

        self.history: dict[str, list[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_f1": [],
        }
        self.best_val_f1 = 0.0
        self.start_epoch = 0

        # Populated by fit()
        self.train_loader: DataLoader | None = None
        self.val_loader: DataLoader | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
        self.criterion: nn.Module | None = None
        self._batch_augs: list | None = None
        self._ema: _EMA | None = None

    # ── Seed ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # ── Build helpers ─────────────────────────────────────────────────────────

    def _build_dataloaders(self) -> None:
        dcfg = self.cfg["data"]
        tcfg = self.cfg["training"]

        base_ds = BeeDataset(
            csv_path=dcfg["train_csv"],
            root_dir=dcfg["root_dir"],
            transform=None,
        )

        indices = list(range(len(base_ds)))
        labels = base_ds.df["label"].tolist()
        train_idx, val_idx = train_test_split(
            indices,
            test_size=dcfg["val_split"],
            stratify=labels,
            random_state=tcfg["seed"],
        )

        train_transform = get_transforms("train", dcfg["image_size_train"], dcfg["augment"])
        val_transform = get_transforms("val", dcfg["image_size_test"])

        train_ds = _SubsetDataset(base_ds, train_idx, train_transform)
        val_ds = _SubsetDataset(base_ds, val_idx, val_transform)

        if dcfg.get("use_weighted_sampler", True):
            sampler = get_weighted_sampler(train_ds)
            train_kwargs = {"sampler": sampler, "shuffle": False}
        else:
            train_kwargs = {"shuffle": True}

        self.train_loader = DataLoader(
            train_ds,
            batch_size=tcfg["batch_size"],
            num_workers=tcfg["workers"],
            pin_memory=True,
            **train_kwargs,
        )
        self.val_loader = DataLoader(
            val_ds,
            batch_size=tcfg["batch_size"],
            shuffle=False,
            num_workers=tcfg["workers"],
            pin_memory=True,
        )

    def _build_optimizer(self) -> None:
        ocfg = self.cfg["optimizer"]

        # Differential learning rates: last linear head vs backbone
        head_keywords = {"fc", "classifier", "head", "last_linear"}
        head_params, backbone_params = [], []
        for name, param in self.model.named_parameters():
            if any(kw in name for kw in head_keywords):
                head_params.append(param)
            else:
                backbone_params.append(param)

        param_groups = [
            {"params": backbone_params, "lr": ocfg["lr_backbone"]},
            {"params": head_params, "lr": ocfg["lr_head"]},
        ]

        name = ocfg["name"].lower()
        wd = ocfg["weight_decay"]
        if name == "adamw":
            self.optimizer = torch.optim.AdamW(param_groups, weight_decay=wd)
        elif name == "adam":
            self.optimizer = torch.optim.Adam(param_groups, weight_decay=wd)
        elif name == "sgd":
            self.optimizer = torch.optim.SGD(
                param_groups,
                weight_decay=wd,
                momentum=ocfg.get("momentum", 0.9),
                nesterov=True,
            )
        else:
            raise ValueError(f"Unknown optimizer: '{name}'. Choose from adamw, adam, sgd.")

    def _build_scheduler(self) -> None:
        scfg = self.cfg["scheduler"]
        epochs = self.cfg["training"]["epochs"]
        name = scfg["name"].lower()
        warmup_epochs = scfg.get("warmup_epochs", 0)

        # Build the main (post-warmup) scheduler
        if name == "cosine":
            main_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=(scfg.get("T_max") or epochs) - warmup_epochs,
                eta_min=scfg.get("eta_min", 1e-6),
            )
        elif name == "step":
            main_sched = torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=scfg.get("step_size", 10),
                gamma=scfg.get("gamma", 0.1),
            )
        elif name in ("none", "constant"):
            main_sched = None
        else:
            raise ValueError(f"Unknown scheduler: '{name}'. Choose from cosine, step, none.")

        # Optionally prepend a linear warmup phase
        if warmup_epochs > 0:
            warmup = torch.optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=scfg.get("warmup_start_factor", 0.1),
                end_factor=1.0,
                total_iters=warmup_epochs,
            )
            if main_sched is not None:
                self.scheduler = torch.optim.lr_scheduler.SequentialLR(
                    self.optimizer,
                    schedulers=[warmup, main_sched],
                    milestones=[warmup_epochs],
                )
            else:
                self.scheduler = warmup
        else:
            self.scheduler = main_sched

    def _build_criterion(self) -> None:
        lcfg = self.cfg["loss"]
        dcfg = self.cfg["data"]

        weight = None
        if lcfg.get("use_class_weights", True):
            df = pd.read_csv(dcfg["train_csv"])
            counts = df["label"].value_counts().sort_index()
            total = counts.sum()
            w = total / (len(counts) * counts.values)
            weight = torch.tensor(w, dtype=torch.float32).to(self.device)

        name = lcfg["name"].lower()
        if name == "cross_entropy":
            self.criterion = nn.CrossEntropyLoss(
                weight=weight,
                label_smoothing=lcfg.get("label_smoothing", 0.0),
            )
        elif name == "focal":
            self.criterion = FocalLoss(
                gamma=lcfg.get("focal_gamma", 2.0),
                weight=weight,
            )
        else:
            raise ValueError(f"Unknown loss: '{name}'. Choose from cross_entropy, focal.")

    def _build_batch_augs(self) -> None:
        acfg = self.cfg.get("augmentation", {})
        num_classes = self.cfg["data"]["num_classes"]
        augs = []
        if acfg.get("mixup_alpha", 0.0) > 0:
            augs.append(MixUp(alpha=acfg["mixup_alpha"], num_classes=num_classes))
        if acfg.get("cutmix_alpha", 0.0) > 0:
            augs.append(CutMix(alpha=acfg["cutmix_alpha"], num_classes=num_classes))
        self._batch_augs = augs if augs else None

    # ── Training loop ─────────────────────────────────────────────────────────

    def _train_epoch(self) -> float:
        self.model.train()
        running_loss = 0.0

        for images, labels in tqdm(self.train_loader, desc="  train", leave=False):
            images = images.to(self.device)
            labels = labels.to(self.device)

            if self._batch_augs:
                aug = random.choice(self._batch_augs)
                images, labels = aug(images, labels)

            self.optimizer.zero_grad()
            loss = self.criterion(self.model(images), labels)
            loss.backward()
            self.optimizer.step()
            if self._ema is not None:
                self._ema.update(self.model)
            running_loss += loss.item() * images.size(0)

        return running_loss / len(self.train_loader.dataset)

    @torch.no_grad()
    def _val_epoch(self) -> tuple[float, float]:
        # Temporarily swap EMA weights in for evaluation
        if self._ema is not None:
            saved = {n: p.data.clone() for n, p in self.model.named_parameters()}
            self._ema.copy_to(self.model)

        self.model.eval()
        running_loss = 0.0
        all_preds: list[int] = []
        all_labels: list[int] = []

        for images, labels in tqdm(self.val_loader, desc="  val  ", leave=False):
            images = images.to(self.device)
            labels = labels.to(self.device)
            logits = self.model(images)
            running_loss += self.criterion(logits, labels).item() * images.size(0)
            all_preds.extend(logits.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

        if self._ema is not None:
            for n, p in self.model.named_parameters():
                p.data.copy_(saved[n])

        avg_loss = running_loss / len(self.val_loader.dataset)
        macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
        return avg_loss, macro_f1

    # ── Public API ────────────────────────────────────────────────────────────

    def fit(self, resume_from: str | Path | None = None) -> dict[str, list[float]]:
        """Train the model for the configured number of epochs.

        Args:
            resume_from: Optional path to a ``.pth`` checkpoint to resume from.

        Returns:
            ``history`` dict with keys ``train_loss``, ``val_loss``, ``val_f1``.
        """
        self._build_dataloaders()
        self._build_optimizer()
        self._build_scheduler()
        self._build_criterion()
        self._build_batch_augs()

        ecfg = self.cfg.get("ema", {})
        if ecfg.get("enabled", False):
            self._ema = _EMA(self.model, decay=ecfg.get("decay", 0.999))
            print(f"EMA enabled (decay={self._ema.decay})")

        if resume_from is not None:
            self.load_checkpoint(resume_from)

        save_dir = Path(self.cfg["output"]["save_dir"])
        save_dir.mkdir(parents=True, exist_ok=True)

        epochs = self.cfg["training"]["epochs"]
        ckpt_every = self.cfg["output"].get("checkpoint_every", 0)

        for epoch in range(self.start_epoch, epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")

            train_loss = self._train_epoch()
            val_loss, val_f1 = self._val_epoch()

            if self.scheduler is not None:
                self.scheduler.step()

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_f1"].append(val_f1)

            print(
                f"  train_loss={train_loss:.4f}  "
                f"val_loss={val_loss:.4f}  "
                f"val_f1={val_f1:.4f}"
            )

            if self.cfg["output"].get("save_best", True) and val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                self.save_checkpoint(save_dir / "best_model.pth")
                print(f"  ↑ New best val_f1={val_f1:.4f} — saved to {save_dir}/best_model.pth")

            if ckpt_every and (epoch + 1) % ckpt_every == 0:
                self.save_checkpoint(save_dir / f"checkpoint_epoch{epoch + 1}.pth")

        return self.history

    def save_checkpoint(self, path: str | Path) -> None:
        """Save model + optimizer + scheduler + history to a ``.pth`` file."""
        torch.save(
            {
                "epoch": len(self.history["train_loss"]),
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": (
                    self.scheduler.state_dict() if self.scheduler else None
                ),
                "ema_state_dict": self._ema.state_dict() if self._ema is not None else None,
                "history": self.history,
                "best_val_f1": self.best_val_f1,
                "config": self.cfg,
            },
            path,
        )

    def load_checkpoint(self, path: str | Path) -> None:
        """Load a checkpoint saved by :meth:`save_checkpoint`."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if self.optimizer and ckpt.get("optimizer_state_dict"):
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if self.scheduler and ckpt.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if self._ema is not None and ckpt.get("ema_state_dict"):
            self._ema.load_state_dict(ckpt["ema_state_dict"])
        self.history = ckpt.get("history", self.history)
        self.best_val_f1 = ckpt.get("best_val_f1", 0.0)
        self.start_epoch = ckpt.get("epoch", 0)
        print(f"Resumed from '{path}' (epoch {self.start_epoch})")

    @torch.no_grad()
    def generate_submission(
        self,
        model_path: str | Path | None = None,
        output_path: str | Path | None = None,
    ) -> pd.DataFrame:
        """Run inference on the test set and write a submission CSV.

        Args:
            model_path:  Optional ``.pth`` checkpoint to load before inference.
                         Defaults to ``output/best_model.pth``.
            output_path: Where to write the CSV.
                         Defaults to ``config.output.submission_path``.

        Returns:
            DataFrame with columns ``[id, label]``.
        """
        if model_path is None:
            model_path = Path(self.cfg["output"]["save_dir"]) / "best_model.pth"

        ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if ckpt.get("ema_state_dict") is not None:
            ema = _EMA(self.model, decay=ckpt["ema_state_dict"]["decay"])
            ema.load_state_dict(ckpt["ema_state_dict"])
            ema.copy_to(self.model)
        self.model.eval()

        dcfg = self.cfg["data"]
        tcfg = self.cfg["training"]

        test_ds = _TestDataset(
            test_dir=dcfg["test_dir"],
            transform=get_transforms("test", dcfg["image_size_test"]),
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=tcfg["batch_size"],
            shuffle=False,
            num_workers=tcfg["workers"],
            pin_memory=True,
        )

        ids, preds = [], []
        for img_ids, images in tqdm(test_loader, desc="Inference"):
            images = images.to(self.device)
            logits = self.model(images)
            ids.extend(img_ids.tolist())
            preds.extend(logits.argmax(dim=1).cpu().tolist())

        df = pd.DataFrame({"id": ids, "label": preds}).sort_values("id").reset_index(drop=True)

        out = Path(output_path or self.cfg["output"]["submission_path"])
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"Submission saved to '{out}' ({len(df)} rows)")
        return df

    def plot_history(self) -> None:
        """Plot training/validation loss and macro F1 curves."""
        import matplotlib.pyplot as plt

        epochs = range(1, len(self.history["train_loss"]) + 1)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        ax1.plot(epochs, self.history["train_loss"], label="train")
        ax1.plot(epochs, self.history["val_loss"], label="val")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title("Loss")
        ax1.legend()

        ax2.plot(epochs, self.history["val_f1"], color="green")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Macro F1")
        ax2.set_title("Validation Macro F1")

        fig.tight_layout()
        plt.show()
