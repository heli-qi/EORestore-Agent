"""Scorer input features: frozen DINOv3 patch features plus hand-computed statistics.

Every image is encoded on the same 8 x 8 region grid in two branches:

  backbone  DINOv3 ViT-L/16 (SAT-493M weights), patch tokens of blocks 5, 11 and 23, the 32 x 32
            token grid average-pooled to 8 x 8: (3072, 8, 8).
  low-level 16 statistics per 64 x 64 pixel region (lowlevel_stats): (16, 8, 8).

A pair (step input, candidate) is turned into one vector by pair_features. The scorer members
were trained on exactly these features, so nothing here may change without retraining them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

GRID = 8
LOW_CHANNELS = 16
DEPTH_LAYERS = [5, 11, 23]
PAIR_CHANNELS = 3 * 1024 + LOW_CHANNELS          # backbone depths concatenated + low-level
PAIR_DIM = 4 + 3 * PAIR_CHANNELS                 # difference stats + [f_in, f_cand, f_cand - f_in]


def lowlevel_stats(rgb01: np.ndarray, grid: int = GRID) -> np.ndarray:
    """(H, W, 3) in [0, 1] -> (16, grid, grid) float32 of per-region statistics.

    Channels: 0 luminance mean, 1 luminance p10, 2 luminance p90, 3-5 per-channel mean, 6-8
    per-channel std, 9 gradient magnitude mean, 10 Laplacian energy, 11 high-frequency energy
    share, 12 local variance, 13 dark-channel mean, 14 saturation mean, 15 local contrast
    (p95 - p5 of luminance).
    """
    import cv2

    h, w = rgb01.shape[:2]
    rh, rw = h // grid, w // grid
    lum = 0.299 * rgb01[..., 0] + 0.587 * rgb01[..., 1] + 0.114 * rgb01[..., 2]
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    lap = cv2.Laplacian(lum.astype(np.float32), cv2.CV_32F, ksize=3)
    dark = rgb01.min(axis=2)
    cmax = rgb01.max(axis=2)
    sat = (cmax - dark) / (cmax + 1e-6)

    out = np.zeros((LOW_CHANNELS, grid, grid), dtype=np.float32)
    for i in range(grid):
        for j in range(grid):
            ys, xs = slice(i * rh, (i + 1) * rh), slice(j * rw, (j + 1) * rw)
            rl = lum[ys, xs]
            rr = rgb01[ys, xs]
            rg = grad[ys, xs]
            rp = lap[ys, xs]
            f = np.fft.rfft2(rl)
            power = np.abs(f) ** 2
            cut = max(1, min(rl.shape) // 4)
            high = power.copy()
            high[:cut, :cut] = 0.0
            out[:, i, j] = [
                rl.mean(), np.percentile(rl, 10), np.percentile(rl, 90),
                rr[..., 0].mean(), rr[..., 1].mean(), rr[..., 2].mean(),
                rr[..., 0].std(), rr[..., 1].std(), rr[..., 2].std(),
                rg.mean(), float(np.mean(rp * rp)),
                float(high.sum() / (power.sum() + 1e-9)),
                rl.var(), dark[ys, xs].mean(), sat[ys, xs].mean(),
                float(np.percentile(rl, 95) - np.percentile(rl, 5)),
            ]
    return out


def pair_features(f_in: np.ndarray, f_cand: np.ndarray) -> np.ndarray:
    """Scorer input for one (step input, candidate) pair.

    Per-region difference statistics (mean, max, p90, p99 of the region difference norms)
    followed by the globally pooled [f_in, f_cand, f_cand - f_in]. Both inputs are (C, 8, 8)
    float32 on the same grid. Returns (PAIR_DIM,).
    """
    diff = f_cand - f_in
    region_norms = np.linalg.norm(diff.reshape(diff.shape[0], -1), axis=0)
    stats = np.array([region_norms.mean(), region_norms.max(),
                      np.quantile(region_norms, 0.90),
                      np.quantile(region_norms, 0.99)], dtype=np.float32)
    pooled = np.concatenate([f_in.mean(axis=(1, 2)), f_cand.mean(axis=(1, 2)),
                             diff.mean(axis=(1, 2))]).astype(np.float32)
    return np.concatenate([stats, pooled])


class ImageEncoder:
    """image file -> (3088, 8, 8) float32: backbone branch stacked on the low-level branch."""

    def __init__(self, dinov3_repo: Path, dinov3_weights: Path, device: str = "cuda") -> None:
        import torch

        dinov3_repo, dinov3_weights = Path(dinov3_repo), Path(dinov3_weights)
        if not (dinov3_repo / "dinov3" / "hub" / "backbones.py").is_file():
            raise FileNotFoundError(
                f"DINOv3 code not found under {dinov3_repo}; run scripts/setup_third_party.sh")
        if not dinov3_weights.is_file():
            raise FileNotFoundError(
                f"DINOv3 weights not found at {dinov3_weights}; see the README (weights)")
        if str(dinov3_repo) not in sys.path:
            sys.path.insert(0, str(dinov3_repo))
        from dinov3.hub.backbones import dinov3_vitl16

        self.torch = torch
        self.device = device
        self.backbone = dinov3_vitl16(weights=str(dinov3_weights)).eval().to(device)
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def __call__(self, path: Path) -> np.ndarray:
        import cv2

        torch = self.torch
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise FileNotFoundError(path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != (512, 512):
            rgb = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_CUBIC)
        rgb01 = rgb.astype(np.float32) / 255.0
        x = torch.from_numpy(rgb01).permute(2, 0, 1)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        x = ((x - mean) / std).unsqueeze(0).to(self.device)
        # bfloat16 autocast on the GPU, as in the paper's runs (on a CPU the backbone runs in
        # float32, so the features and possibly some decisions differ slightly).
        with torch.no_grad(), torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
            feats = self.backbone.get_intermediate_layers(x, n=DEPTH_LAYERS, reshape=True)
        f = torch.cat([t.float() for t in feats], dim=1)          # (1, 3072, 32, 32)
        f = torch.nn.functional.adaptive_avg_pool2d(f, GRID)      # (1, 3072, 8, 8)
        bb = f.squeeze(0).cpu().numpy()
        both = np.concatenate([bb, lowlevel_stats(rgb01)], axis=0)
        # The members were trained on float16 features; the round trip keeps inference identical.
        return both.astype(np.float16).astype(np.float32)
