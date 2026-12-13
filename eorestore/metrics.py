"""The image quality metrics of the paper's evaluation.

* Images are read as RGB in [0, 1] (``load_rgb_float``).
* PSNR and SSIM come from scikit-image with data range 1.0; SSIM keeps scikit-image's default 7 x 7
  uniform window. LPIPS is pyiqa's ``lpips`` metric (version 0.1, AlexNet features).
* A prediction whose size differs from its reference is resized to the reference size by bicubic
  interpolation (``resize_to``) before scoring.
* ``masked_psnr`` and ``dark_channel_mean`` are the two extra metrics of the real-pair table:
  PSNR inside the cloud mask (PSNRc) and the mean dark channel of the output (DC).
* ``resize_like_reference`` is the extra step of the synthetic evaluation: an image whose size
  differs from the clean reference is first resized with PIL bicubic and saved, then scored.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import minimum_filter
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def load_rgb_float(path) -> np.ndarray:
    """Load an image as a float32 RGB array in [0, 1], H x W x 3."""
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    if img.max() > 1.0:
        img = img / 255.0
    return img


def resize_to(img: np.ndarray, target_hw) -> np.ndarray:
    """Bicubic resize of an H x W x C float32 array to (H, W), clamped to [0, 1]."""
    t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    t = F.interpolate(t, size=target_hw, mode="bicubic", align_corners=False).clamp(0, 1)
    return t.squeeze(0).permute(1, 2, 0).numpy()


def _pair(pred, ref) -> tuple[np.ndarray, np.ndarray]:
    p, r = load_rgb_float(pred), load_rgb_float(ref)
    if p.shape != r.shape:
        p = resize_to(p, r.shape[:2])
    return p, r


def psnr(pred, ref) -> float:
    p, r = _pair(pred, ref)
    return float(peak_signal_noise_ratio(r, p, data_range=1.0))


def ssim(pred, ref) -> float:
    p, r = _pair(pred, ref)
    return float(structural_similarity(r, p, channel_axis=2, data_range=1.0))


class Lpips:
    """pyiqa's LPIPS (v0.1, AlexNet). pyiqa downloads its weights on first use."""

    def __init__(self, device: str = "cuda"):
        import pyiqa

        self.device = device
        self.metric = pyiqa.create_metric("lpips", device=device)

    def __call__(self, pred, ref) -> float:
        p, r = load_rgb_float(pred), load_rgb_float(ref)
        if p.shape != r.shape:
            p = resize_to(p, r.shape[:2])
            pt = torch.from_numpy(p).permute(2, 0, 1).unsqueeze(0).to(self.device)
            rt = torch.from_numpy(r).permute(2, 0, 1).unsqueeze(0).to(self.device)
            return float(self.metric(pt, rt).item())
        return float(self.metric(str(pred), str(ref)).item())


def masked_psnr(pred, ref, mask) -> float:
    """PSNR over the pixels where the boolean ``mask`` is True (inf for identical pixels)."""
    p, r = _pair(pred, ref)
    m = np.asarray(mask)
    if m.dtype != np.bool_:
        raise TypeError(f"mask must be boolean, got dtype {m.dtype}")
    if m.shape != r.shape[:2]:
        raise ValueError(f"mask shape {m.shape} does not match the reference {r.shape[:2]} ({ref})")
    if not m.any():
        raise ValueError(f"mask selects no pixel ({pred} vs {ref})")
    d = (r - p)[m]
    mse = float(np.mean(d ** 2, dtype=np.float64))
    if mse == 0.0:
        return math.inf
    return float(10.0 * np.log10(1.0 / mse))


def dark_channel_mean(image, patch: int = 15) -> float:
    """Per-pixel minimum over R, G and B, a patch x patch minimum filter (edges padded with the
    nearest pixel), then the mean over the image. Accepts a path or an H x W x 3 array."""
    if isinstance(image, (str, Path)):
        x = load_rgb_float(Path(image))
    else:
        a = np.asarray(image)
        if a.ndim != 3 or a.shape[2] != 3:
            raise ValueError(f"expected an H x W x 3 RGB array, got shape {a.shape}")
        x = a.astype(np.float32) / 255.0 if a.dtype == np.uint8 else a.astype(np.float32)
    return float(minimum_filter(x.min(axis=2), size=patch, mode="nearest").mean())


def resize_like_reference(img_path: Path, ref_path: Path, tmp_dir: Path) -> Path:
    """Return ``img_path`` if it has the reference's size; otherwise resize it to that size with
    PIL bicubic, save it under ``tmp_dir`` and return the new path."""
    img = Image.open(img_path)
    ref = Image.open(ref_path)
    if img.size == ref.size:
        return img_path
    key = hashlib.sha256(str(img_path).encode()).hexdigest()[:10]
    out = Path(tmp_dir) / f"resized_{key}_{Path(img_path).name}"
    img.resize(ref.size, Image.BICUBIC).save(out)
    return out
