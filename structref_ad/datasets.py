"""Multi-class industrial anomaly detection dataset loaders, perturbations, and clean mask decoding."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

MVTEC_CLASSES: Tuple[str, ...] = (
    "carpet", "grid", "leather", "tile", "wood",
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
)

VISA_CLASSES: Tuple[str, ...] = (
    "candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1",
    "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
)

MPDD_CLASSES: Tuple[str, ...] = (
    "bracket_black", "bracket_brown", "bracket_white",
    "connector", "metal_plate", "tubes",
)

DATASET_CLASSES: Dict[str, Tuple[str, ...]] = {
    "mvtec": MVTEC_CLASSES,
    "visa": VISA_CLASSES,
    "mpdd": MPDD_CLASSES,
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MASK_MODES = ("nearest", "legacy_bilinear_int")


def image_transforms(resize: int = 329, crop: int = 288) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((resize, resize), interpolation=InterpolationMode.BILINEAR),
            transforms.CenterCrop(crop),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def mask_transforms(resize: int = 329, crop: int = 288, mask_mode: str = "nearest") -> transforms.Compose:
    if mask_mode not in MASK_MODES:
        raise ValueError(f"Unsupported mask_mode {mask_mode!r}; expected one of {MASK_MODES}")
    interp = InterpolationMode.NEAREST if mask_mode == "nearest" else InterpolationMode.BILINEAR
    return transforms.Compose(
        [
            transforms.Resize((resize, resize), interpolation=interp),
            transforms.CenterCrop(crop),
            transforms.ToTensor(),
        ]
    )


def _find_mask(gt_dir: Path, stem: str) -> Optional[Path]:
    for candidate in (gt_dir / f"{stem}_mask.png", gt_dir / f"{stem}.png"):
        if candidate.is_file():
            return candidate
    return None


def scan_industrial_dataset(
    root: str | Path,
    dataset: str = "mvtec",
    categories: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Scan an MVTec-structured multi-class industrial dataset directory."""
    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root_path}")

    if categories is not None:
        class_order = list(categories)
    elif dataset in DATASET_CLASSES:
        class_order = list(DATASET_CLASSES[dataset])
    else:
        class_order = sorted(
            p.name for p in root_path.iterdir() if p.is_dir() and (p / "train" / "good").is_dir()
        )
        if not class_order:
            raise ValueError(f"No MVTec-structured categories found under {root_path}")

    train_rows: List[Dict[str, object]] = []
    test_rows: List[Dict[str, object]] = []

    for cat in class_order:
        good_dir = root_path / cat / "train" / "good"
        if not good_dir.is_dir():
            raise FileNotFoundError(f"Missing normal training directory: {good_dir}")
        train_imgs = sorted(p for p in good_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        for img_path in train_imgs:
            train_rows.append(
                {
                    "global_id": len(train_rows),
                    "category": cat,
                    "relative_path": img_path.relative_to(root_path).as_posix(),
                    "label": 0,
                    "mask": None,
                }
            )

        test_dir = root_path / cat / "test"
        if not test_dir.is_dir():
            raise FileNotFoundError(f"Missing test directory: {test_dir}")
        for defect_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
            defect_imgs = sorted(p for p in defect_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
            is_normal = defect_dir.name == "good"
            for img_path in defect_imgs:
                mask_path = None
                if not is_normal:
                    gt_dir = root_path / cat / "ground_truth" / defect_dir.name
                    mask_path = _find_mask(gt_dir, img_path.stem)
                    if mask_path is None:
                        raise FileNotFoundError(f"Missing ground-truth mask for {img_path} in {gt_dir}")
                test_rows.append(
                    {
                        "global_id": len(test_rows),
                        "category": cat,
                        "relative_path": img_path.relative_to(root_path).as_posix(),
                        "label": 0 if is_normal else 1,
                        "mask": None if mask_path is None else mask_path.relative_to(root_path).as_posix(),
                    }
                )

    return {"class_order": class_order, "train": train_rows, "test": test_rows}


def apply_perturbation(
    image: Image.Image,
    mask: Optional[Image.Image],
    perturbation: str,
    sample_index: int,
    seed: int = 0,
) -> Tuple[Image.Image, Optional[Image.Image]]:
    """Apply deterministic industrial imaging perturbations."""
    if perturbation in ("none", "", None):
        return image, mask

    rng = np.random.default_rng(seed + sample_index * 10007)
    if perturbation == "gaussian":
        arr = np.asarray(image, dtype=np.float32) / 255.0
        noise = rng.normal(0.0, 0.01, size=arr.shape).astype(np.float32)
        perturbed = np.clip(np.round((arr + noise) * 255.0), 0, 255).astype(np.uint8)
        return Image.fromarray(perturbed), mask

    if perturbation == "color":
        b = float(rng.uniform(0.9, 1.1))
        c = float(rng.uniform(0.9, 1.1))
        s = float(rng.uniform(0.9, 1.1))
        h = float(rng.uniform(-0.1, 0.1))
        out = TF.adjust_hue(TF.adjust_saturation(TF.adjust_contrast(TF.adjust_brightness(image, b), c), s), h)
        return out, mask

    if perturbation == "rotation":
        angle = float(rng.uniform(-5.0, 5.0))
        out_img = TF.rotate(image, angle, interpolation=InterpolationMode.BILINEAR, fill=0)
        out_mask = (
            TF.rotate(mask, angle, interpolation=InterpolationMode.NEAREST, fill=0)
            if mask is not None
            else None
        )
        return out_img, out_mask

    raise ValueError(f"Unsupported perturbation: {perturbation!r}")


class IndustrialImageDataset(Dataset):
    """Dataset yielding normalized RGB images and sample metadata."""

    def __init__(
        self,
        root: str | Path,
        rows: Sequence[Dict[str, object]],
        class_order: Sequence[str],
        resize: int = 329,
        crop: int = 288,
        perturbation: str = "none",
        seed: int = 0,
    ) -> None:
        self.root = Path(root)
        self.rows = list(rows)
        self.class_to_idx = {c: i for i, c in enumerate(class_order)}
        self.transform = image_transforms(resize=resize, crop=crop)
        self.perturbation = perturbation
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, object]:
        row = self.rows[index]
        global_id = int(row.get("global_id", index))
        with Image.open(self.root / str(row["relative_path"])) as im:
            rgb = im.convert("RGB")
            if self.perturbation != "none":
                rgb, _ = apply_perturbation(rgb, None, self.perturbation, index, self.seed)
            tensor = self.transform(rgb)
        return {
            "image": tensor,
            "index": index,
            "sample_id": global_id,
            "class_id": self.class_to_idx[str(row["category"])],
            "label": int(row["label"]),
        }


def load_ground_truth_mask(
    root: str | Path,
    row: Dict[str, object],
    sample_index: int = 0,
    resize: int = 329,
    crop: int = 288,
    perturbation: str = "none",
    seed: int = 0,
    mask_mode: str = "nearest",
) -> np.ndarray:
    """Decode binary pixel mask in the [crop, crop] evaluation field of view.

    Default 'nearest' preserves thin defect masks cleanly without bilinear integer truncation.
    """
    if not int(row["label"]) or row["mask"] is None:
        return np.zeros((crop, crop), dtype=bool)
    with Image.open(Path(root) / str(row["mask"])) as im:
        mask_l = im.convert("L")
        if perturbation == "rotation":
            _, mask_l = apply_perturbation(mask_l, mask_l, perturbation, sample_index, seed)
        t = mask_transforms(resize=resize, crop=crop, mask_mode=mask_mode)(mask_l).numpy().reshape(crop, crop)
        if mask_mode == "nearest":
            return t > 0.0
        return t.astype(int) > 0
