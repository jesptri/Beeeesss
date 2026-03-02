"""
Dataset and transforms for the Beeeesss bee species classification task.

Structure
---------
1. Custom Transforms      – torchvision v2-compatible extras
2. Batch Augmentations    – MixUp, CutMix stubs (operate on (images, labels) batches)
3. Minority Augmentation  – BeeForegroundSwap stub (extract bee, paste on new background)
4. BeeDataset             – torch.utils.data.Dataset
5. Helpers                – get_transforms(), get_weighted_sampler()
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Literal

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision.transforms import v2


# ─── 1. Custom Transforms ─────────────────────────────────────────────────────

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class SquarePad:
    """Pad a PIL image to a square with a constant fill, preserving aspect ratio.

    Place this *before* ``v2.Resize`` so the bee is never distorted.

    Args:
        fill: RGB fill colour for the padding (default: black).
    """

    def __init__(self, fill: tuple[int, int, int] = (0, 0, 0)):
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        side = max(w, h)
        out = Image.new("RGB", (side, side), self.fill)
        out.paste(img, ((side - w) // 2, (side - h) // 2))
        return out

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(fill={self.fill})"


# ─── 2. Batch Augmentations ───────────────────────────────────────────────────
# Applied to *batches* in the training loop, after DataLoader collation.
#
# Input:  images Tensor[B,C,H,W] float,  labels Tensor[B] int
# Output: images Tensor[B,C,H,W] float,  labels Tensor[B, num_classes] float (soft)
#
# Soft labels work directly with nn.CrossEntropyLoss (PyTorch >= 1.10).
#
# Two usage patterns are supported:
#
#   A) Manual (apply in the training loop):
#       mixup = MixUp(alpha=0.4, num_classes=47)
#       for images, labels in loader:
#           images, labels = mixup(images, labels)
#           loss = criterion(model(images), labels)
#
#   B) Via collate_fn (applied at DataLoader collation time):
#       loader = DataLoader(dataset, batch_size=32,
#                           collate_fn=MixUp(alpha=0.4, num_classes=47).collate_fn)


from torch.utils.data import default_collate


class MixUp:
    """MixUp augmentation [Zhang et al., 2018] wrapping ``torchvision.transforms.v2.MixUp``.

    Samples a mixing coefficient λ ~ Beta(alpha, alpha) and returns:
        image  = λ·x_i + (1-λ)·x_j
        label  = λ·y_i + (1-λ)·y_j   (one-hot soft vector, shape [B, num_classes])

    Args:
        alpha:       Beta-distribution concentration parameter (typical: 0.2–1.0).
                     Higher → closer to 0.5 mixing; lower → mostly one image.
        num_classes: Number of output classes.
    """

    def __init__(self, alpha: float = 0.2, num_classes: int = 50):
        self.alpha = alpha
        self.num_classes = num_classes
        self._transform = v2.MixUp(alpha=alpha, num_classes=num_classes)

    def __call__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._transform(images, labels)

    @property
    def collate_fn(self):
        """DataLoader-compatible collate function that applies MixUp at collation time.

        Usage::

            loader = DataLoader(dataset, batch_size=32,
                                collate_fn=MixUp(alpha=0.4, num_classes=47).collate_fn)
        """
        transform = self._transform

        def _collate(batch):
            return transform(*default_collate(batch))

        return _collate


class CutMix:
    """CutMix augmentation [Yun et al., 2019] wrapping ``torchvision.transforms.v2.CutMix``.

    Cuts a random rectangle from image x_j and pastes it onto x_i.
    Labels are mixed proportionally to the area of the replaced patch:
        label = (1-λ)·y_i + λ·y_j   (one-hot soft vector, shape [B, num_classes])

    Args:
        alpha: Beta-distribution parameter controlling patch size (typical: 0.5–1.5).
        num_classes: Number of output classes.
    """

    def __init__(self, alpha: float = 1.0, num_classes: int = 50):
        self.alpha = alpha
        self.num_classes = num_classes
        self._transform = v2.CutMix(alpha=alpha, num_classes=num_classes)

    def __call__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._transform(images, labels)

    @property
    def collate_fn(self):
        """DataLoader-compatible collate function that applies CutMix at collation time.

        Usage::

            loader = DataLoader(dataset, batch_size=32,
                                collate_fn=CutMix(alpha=1.0, num_classes=47).collate_fn)
        """
        transform = self._transform

        def _collate(batch):
            return transform(*default_collate(batch))

        return _collate


# ─── 3. Minority-class Augmentation ───────────────────────────────────────────


class BeeForegroundSwap:
    """Extract a bee from an image and composite it onto a random background.

    Targeted at the most under-represented classes (long tail) where gathering
    more real examples is infeasible.  Foreground extraction can be done with
    GrabCut, a saliency model, or a lightweight segmentation network.

    This is a **sample-level** augment: it receives a single PIL image and
    returns a PIL image.  Pass it as ``minority_augment`` to :class:`BeeDataset`
    and it will be applied automatically to classes whose count is below
    ``minority_threshold``.

    Args:
        backgrounds_dir:    Directory of background images to composite onto.
        minority_threshold: Classes with ≤ this many training samples are
                            eligible for this augmentation.

    Usage::

        fg_swap = BeeForegroundSwap(
            backgrounds_dir="data/backgrounds",
            minority_threshold=20,
        )
        train_ds = BeeDataset(
            "data/train.csv", "data/",
            transform=get_transforms("train"),
            minority_augment=fg_swap,
        )
    """

    def __init__(
        self,
        backgrounds_dir: str | Path,
        minority_threshold: int = 20,
    ):
        self.backgrounds_dir = Path(backgrounds_dir)
        self.minority_threshold = minority_threshold

    def __call__(self, image: Image.Image, label: int) -> Image.Image:
        raise NotImplementedError(
            "BeeForegroundSwap will be implemented in a future step."
        )


# ─── 4. BeeDataset ────────────────────────────────────────────────────────────


class BeeDataset(Dataset):
    """PyTorch Dataset for the bee species classification task.

    Expects a CSV with columns:
        - ``id``:    path to the image relative to ``root_dir``
                     (e.g. ``train/Andrena bicolor/abc123.jpg``).
        - ``label``: integer class index (absent in test set).

    Args:
        csv_path:         Path to ``train.csv`` or ``test.csv``.
        root_dir:         Root directory that contains the image paths
                          (e.g. ``"data/"``).
        transform:        torchvision v2 transform pipeline applied to every
                          sample.  Build one with :func:`get_transforms`.
        minority_augment: Optional :class:`BeeForegroundSwap` applied before
                          ``transform`` to samples whose class count is below
                          its ``minority_threshold``.
        return_path:      When ``True``, ``__getitem__`` returns a third value
                          with the absolute image path (useful for error
                          analysis).

    Example::

        train_ds = BeeDataset(
            csv_path="data/train.csv",
            root_dir="data/",
            transform=get_transforms("train"),
        )
        loader = DataLoader(
            train_ds,
            batch_size=32,
            sampler=get_weighted_sampler(train_ds),
        )
    """

    def __init__(
        self,
        csv_path: str | Path,
        root_dir: str | Path,
        transform: Callable | None = None,
        minority_augment: BeeForegroundSwap | None = None,
        return_path: bool = False,
    ):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.minority_augment = minority_augment
        self.return_path = return_path

        self._has_labels = "label" in self.df.columns
        self._class_counts: dict[int, int] = (
            self.df["label"].value_counts().to_dict() if self._has_labels else {}
        )

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.root_dir / row["id"]
        image = Image.open(img_path).convert("RGB")

        label = int(row["label"]) if self._has_labels else -1

        # Minority-class augmentation (PIL → PIL, before tensor conversion)
        if (
            self.minority_augment is not None
            and self._has_labels
            and self._class_counts.get(label, 0)
            <= self.minority_augment.minority_threshold
        ):
            image = self.minority_augment(image, label)

        if self.transform is not None:
            image = self.transform(image)

        if self.return_path:
            return image, label, str(img_path)
        return image, label

    # ------------------------------------------------------------------
    def get_class_weights(self) -> torch.Tensor:
        """Return per-sample weights for :class:`~torch.utils.data.WeightedRandomSampler`.

        Each sample's weight is ``1 / count(its class)``, so every class has
        equal expected frequency in a sampled mini-batch.
        """
        if not self._has_labels:
            raise ValueError("Test set has no labels; cannot compute class weights.")
        counts = self.df["label"].map(self._class_counts)
        return torch.tensor((1.0 / counts).to_numpy(), dtype=torch.float32)


# ─── 5. Helpers ───────────────────────────────────────────────────────────────


def get_transforms(
    split: Literal["train", "val", "test"] = "train",
    image_size: int = 224,
    augment: bool = True,
) -> v2.Compose:
    """Build a torchvision v2 transform pipeline.

    Args:
        split:      ``"train"``, ``"val"``, or ``"test"``.  Validation and test
                    splits receive only resize + normalise (deterministic).
        image_size: Output spatial size (square).
        augment:    Set to ``False`` to skip augmentations even for the train
                    split (e.g. during feature extraction or debugging).

    Returns:
        A :class:`~torchvision.transforms.v2.Compose` pipeline.

    Pipeline (train)::

        SquarePad → Resize → flips → rotation → ColorJitter
        → RandomAffine → RandomGrayscale → ToImage → ToDtype
        → RandomErasing → Normalize

    Pipeline (val/test)::

        SquarePad → Resize → ToImage → ToDtype → Normalize
    """
    to_tensor = [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ]
    normalize = [v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]

    if split == "train" and augment:
        return v2.Compose(
            [
                SquarePad(),
                v2.Resize((image_size, image_size)),
                v2.RandomHorizontalFlip(p=0.5),
                v2.RandomVerticalFlip(p=0.2),
                v2.RandomRotation(degrees=30),
                v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
                v2.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.85, 1.15)),
                v2.RandomGrayscale(p=0.05),
                *to_tensor,
                v2.RandomErasing(p=0.2, scale=(0.02, 0.15)),
                *normalize,
            ]
        )

    return v2.Compose(
        [
            SquarePad(),
            v2.Resize((image_size, image_size)),
            *to_tensor,
            *normalize,
        ]
    )


def get_weighted_sampler(dataset: BeeDataset) -> WeightedRandomSampler:
    """Create a sampler that oversamples minority classes for balanced mini-batches.

    Pass the returned sampler to :class:`~torch.utils.data.DataLoader` instead
    of using ``shuffle=True``.

    Usage::

        sampler = get_weighted_sampler(train_dataset)
        loader  = DataLoader(train_dataset, batch_size=32, sampler=sampler)
    """
    weights = dataset.get_class_weights()
    return WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True,
    )
