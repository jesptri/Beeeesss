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

import random
from pathlib import Path
from typing import Callable, Literal

import cv2
import numpy as np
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

    Uses **SAM** (Segment Anything Model, ``facebook/sam-vit-base``) to produce
    a high-quality foreground mask with a center-point prompt.  The model is
    downloaded from HuggingFace on first call (~375 MB) and cached locally.
    Requires the ``transformers`` package (``uv add transformers``).

    This is a **sample-level** augment: it receives a single PIL image and
    returns a PIL image.  Pass it as ``minority_augment`` to :class:`BeeDataset`
    and it will be applied automatically to classes whose count is below
    ``minority_threshold``.

    Background choice
    -----------------
    Natural scene images (flowers, meadow, garden, tree bark) give the most
    realistic augmented samples because they match the distribution of real bee
    photos.  A practical source is to take photos from majority-class entries in
    the training set, heavily blur them (simulating bokeh), and save them to
    ``backgrounds_dir``.

    If ``backgrounds_dir`` is ``None`` or empty, a synthetic background is
    generated from the image's own border pixels with strong Gaussian blur.
    This gives a plausible bokeh-like backdrop with consistent colour tones.

    Args:
        backgrounds_dir:    Directory of ``.jpg``/``.png`` images to composite
                            onto.  ``None`` falls back to the synthetic backdrop.
        minority_threshold: Classes with ≤ this many training samples are
                            eligible for this augmentation.
        sam_model:          HuggingFace model ID for SAM
                            (default ``"facebook/sam-vit-base"``).
        device:             ``"cuda"`` or ``"cpu"``.  Auto-detected if ``None``.

    Usage::

        fg_swap = BeeForegroundSwap(
            backgrounds_dir="data/backgrounds",  # optional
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
        backgrounds_dir: str | Path | None = None,
        minority_threshold: int = 20,
        sam_model: str = "facebook/sam-vit-base",
        device: str | None = None,
    ):
        self.backgrounds_dir = Path(backgrounds_dir) if backgrounds_dir else None
        self.minority_threshold = minority_threshold
        self._sam_model_name = sam_model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._model = None
        self._processor = None
        self._bg_paths: list[Path] = []

        if self.backgrounds_dir is not None and self.backgrounds_dir.exists():
            self._bg_paths = sorted(
                p
                for p in self.backgrounds_dir.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            )

    # ------------------------------------------------------------------
    def _load_model(self) -> None:
        """Lazy-load SAM on first use (downloads ~375 MB on first call)."""
        if self._model is not None:
            return
        try:
            from transformers import SamModel, SamProcessor
        except ImportError as exc:
            raise ImportError(
                "BeeForegroundSwap requires the 'transformers' package. "
                "Install it with:  uv add transformers"
            ) from exc

        self._processor = SamProcessor.from_pretrained(self._sam_model_name)
        self._model = SamModel.from_pretrained(self._sam_model_name).to(self.device)
        self._model.eval()

    def _get_mask(self, image: Image.Image) -> np.ndarray:
        """Return a boolean H×W mask — True where the bee is."""
        self._load_model()

        w, h = image.size
        # Assume the bee is the main centred subject → single centre-point prompt.
        input_points = [[[w // 2, h // 2]]]

        inputs = self._processor(image, input_points=input_points, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)

        # Upsample low-res SAM masks back to the original image size.
        masks = self._processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )
        # SAM returns 3 candidate masks per point; pick the one with the
        # highest predicted IoU score.
        # outputs.iou_scores: [batch=1, num_points=1, num_masks=3]
        scores = outputs.iou_scores[0, 0]  # shape [3]
        best = int(scores.argmax())
        return masks[0][0, best].numpy()  # bool array (H, W)

    def _get_background(self, image: Image.Image) -> Image.Image:
        """Return a background PIL image matching the source image size."""
        w, h = image.size

        if self._bg_paths:
            bg = Image.open(random.choice(self._bg_paths)).convert("RGB")
            bw, bh = bg.size
            side = min(bw, bh)
            bg = bg.crop(
                ((bw - side) // 2, (bh - side) // 2,
                 (bw + side) // 2, (bh + side) // 2)
            )
            return bg.resize((w, h), Image.BILINEAR)

        # Fallback: derive background colour from the image borders (which are
        # typically out-of-focus background), add subtle noise, then blur
        # strongly to simulate bokeh.
        arr = np.array(image)
        border = max(10, min(h, w) // 10)
        border_pixels = np.concatenate(
            [
                arr[:border, :].reshape(-1, 3),
                arr[-border:, :].reshape(-1, 3),
                arr[:, :border].reshape(-1, 3),
                arr[:, -border:].reshape(-1, 3),
            ],
            axis=0,
        )
        median_color = np.median(border_pixels, axis=0).astype(np.int16)
        noise = np.random.randint(-20, 21, (h, w, 3), dtype=np.int16)
        bg_arr = np.clip(median_color[np.newaxis, np.newaxis] + noise, 0, 255).astype(
            np.uint8
        )
        # Kernel must be odd; make it large enough to erase any structure.
        k = min(h, w) // 4
        k = k + 1 if k % 2 == 0 else k
        bg_arr = cv2.GaussianBlur(bg_arr, (k, k), 0)
        return Image.fromarray(bg_arr)

    # ------------------------------------------------------------------
    def __call__(self, image: Image.Image, label: int) -> Image.Image:
        mask_arr = self._get_mask(image)
        mask_pil = Image.fromarray((mask_arr * 255).astype(np.uint8), mode="L")
        background = self._get_background(image)
        result = background.copy()
        result.paste(image, mask=mask_pil)
        return result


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

        SquarePad → Resize → flips → full rotation (±180°) → ColorJitter
        → RandomAutocontrast → RandomEqualize → RandomAffine → RandomGrayscale
        → ToImage → ToDtype → RandomErasing → Normalize

    Note: MixUp and CutMix are batch-level augmentations applied separately in
    the training loop (see :class:`MixUp` and :class:`CutMix`).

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
                v2.RandomVerticalFlip(p=0.5),
                # Full rotation — bees are photographed from any angle including upside-down
                v2.RandomRotation(degrees=180),
                # Aggressive colorimetric augmentation
                v2.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.15),
                v2.RandomAutocontrast(p=0.3),
                v2.RandomEqualize(p=0.1),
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
