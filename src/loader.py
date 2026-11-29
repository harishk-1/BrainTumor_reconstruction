"""Load MSD-style NIfTI data (4D multi-modal or plain 3D) + optional mask, and validate it."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import json

import nibabel as nib
import numpy as np

DEFAULT_MODALITIES = ["FLAIR", "T1w", "t1gd", "T2w"]                    # MSD Task01 channel order
DEFAULT_LABELS = {1: "edema", 2: "non-enhancing tumor", 3: "enhancing tumour"}   # MSD Task01


@dataclass
class Case:
    case_id: str
    modality: str                 # which channel was picked for display
    image: np.ndarray             # 3D float32, shape (X, Y, Z)
    mask: np.ndarray              # 3D uint8 label volume (all zeros if no mask was given)
    affine: np.ndarray            # 4x4 voxel -> world (mm); nibabel convention = RAS+
    spacing: tuple                # (sx, sy, sz) in mm
    orientation: tuple            # e.g. ('R', 'A', 'S')
    labels: dict                  # {1: 'edema', ...}
    has_mask: bool = True
    surface_image: Optional[np.ndarray] = None   # CSF-dark channel (FLAIR) used to carve sulci; None -> use image

    @property
    def shape(self):
        return self.image.shape


def _build_case(img, msk, channel, modality, labels, case_id, surface_channel=None):
    """Shared validation + extraction. labels=None -> derive names from the mask contents."""
    if img.ndim == 4:
        if not 0 <= channel < img.shape[3]:
            raise ValueError(f"Channel {channel} out of range for image with {img.shape[3]} channels")
        shape3 = img.shape[:3]
        image = np.asarray(img.dataobj[..., channel], dtype=np.float32)
    elif img.ndim == 3:
        shape3 = img.shape
        image = np.asarray(img.dataobj, dtype=np.float32)
    else:
        raise ValueError(f"Expected a 3D or 4D image, got shape {img.shape}")
    image = np.nan_to_num(image)

    surface_image = None
    if img.ndim == 4 and surface_channel is not None and surface_channel != channel:
        surface_image = np.nan_to_num(np.asarray(img.dataobj[..., surface_channel], dtype=np.float32))

    if msk is None:
        mask, has_mask = np.zeros(shape3, np.uint8), False
    else:
        if msk.ndim == 3:
            data = np.asarray(msk.dataobj)
        elif msk.ndim == 4 and msk.shape[3] == 1:
            data = np.asarray(msk.dataobj)[..., 0]
        else:
            raise ValueError(f"Mask must be a 3D label volume, got shape {msk.shape}")
        if data.shape != shape3:
            raise ValueError(f"Shape mismatch: image {shape3} vs mask {data.shape}")
        if not np.allclose(img.affine, msk.affine, atol=1e-3):
            raise ValueError("Image and mask affines differ; they are not spatially aligned.")
        data = np.rint(np.nan_to_num(data)).astype(np.int64)
        if data.min() < 0 or data.max() > 255:
            raise ValueError("Mask labels must be integers in 0..255")
        mask, has_mask = data.astype(np.uint8), True

    present = set(np.unique(mask).tolist()) - {0}
    if labels is None:
        labels = {v: DEFAULT_LABELS.get(v, f"label_{v}") for v in sorted(present)}
    unknown = present - set(labels)
    if unknown:
        raise ValueError(f"Mask has labels not in the label map: {sorted(unknown)}")

    return Case(
        case_id=case_id,
        modality=modality,
        image=image,
        mask=mask,
        affine=img.affine.copy(),
        spacing=tuple(float(z) for z in img.header.get_zooms()[:3]),
        orientation=tuple(nib.aff2axcodes(img.affine)),
        labels=labels,
        has_mask=has_mask,
        surface_image=surface_image,
    )


def load_case(root, case_id="BRATS_001", modality="FLAIR"):
    """root = MSD folder containing imagesTr/, labelsTr/, dataset.json."""
    root = Path(root)
    meta = json.loads((root / "dataset.json").read_text())

    # Label/modality maps come from the dataset file, never hard-coded.
    modalities = {v.lower(): int(k) for k, v in meta["modality"].items()}
    labels = {int(k): v for k, v in meta["labels"].items() if int(k) != 0}
    if modality.lower() not in modalities:
        raise ValueError(f"Unknown modality '{modality}'. Available: {list(meta['modality'].values())}")

    img = nib.load(root / "imagesTr" / f"{case_id}.nii.gz")
    msk = nib.load(root / "labelsTr" / f"{case_id}.nii.gz")
    return _build_case(img, msk, modalities[modality.lower()], modality, labels, case_id,
                       surface_channel=modalities.get("flair"))


def load_from_files(image_path, mask_path=None, modality="FLAIR", labels=None, case_id=None):
    """Load any uploaded NIfTI image (3D, or 4D multi-channel) with an optional label mask.

    modality: channel name (MSD order FLAIR/T1w/t1gd/T2w when 4 channels) or a channel index.
    labels:   optional {int: name} overrides; unnamed labels become 'label_<n>'.
    """
    image_path = Path(image_path)
    img = nib.load(str(image_path))
    msk = nib.load(str(mask_path)) if mask_path else None

    if img.ndim == 4:
        n = img.shape[3]
        names = DEFAULT_MODALITIES if n == 4 else [f"channel_{i}" for i in range(n)]
        key = str(modality).strip()
        lowered = [x.lower() for x in names]
        if key.isdigit():
            ch = int(key)
        elif key.lower() in lowered:
            ch = lowered.index(key.lower())
        else:
            raise ValueError(f"Unknown modality '{modality}'. Available: {names} (or a channel index)")
        if not 0 <= ch < n:
            raise ValueError(f"Channel {ch} out of range: image has {n} channels")
        name = names[ch]
    else:
        ch, name = 0, "single-channel"

    cid = case_id or image_path.name.replace(".nii.gz", "").replace(".nii", "")
    case = _build_case(img, msk, ch, name, None, cid, surface_channel=0 if img.ndim == 4 and img.shape[3] == 4 else None)
    if labels:
        case.labels = {**case.labels, **{int(k): v for k, v in labels.items()}}
    return case
