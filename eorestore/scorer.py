"""Scorer and selection rule.

For a step input x and a candidate y the scorer predicts three changes, each oriented so that a
positive value is an improvement:

    dPSNR  = PSNR(y) - PSNR(x)
    dSSIM  = SSIM(y) - SSIM(x)
    dLPIPS = LPIPS(x) - LPIPS(y)

The prediction is the mean of seven MLP members, one per training seed. Each member normalises the
pair features with its stored mean and standard deviation, applies Linear-GELU-Linear and rescales
the three outputs with its stored target scales.

Selection (Algorithm 1): the step input is a candidate with all three changes equal to zero by
definition. A tool candidate is eligible when all three predicted changes are non-negative. The
eligible tool with the largest predicted dPSNR is executed if that prediction is strictly positive;
otherwise the step abstains and the input is kept.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from eorestore.features import PAIR_DIM, ImageEncoder, pair_features

HEADS = ("psnr", "ssim", "lpips")


@dataclass(frozen=True)
class Prediction:
    psnr: float
    ssim: float
    lpips: float

    @property
    def eligible(self) -> bool:
        return self.psnr >= 0.0 and self.ssim >= 0.0 and self.lpips >= 0.0

    def as_dict(self) -> dict[str, float]:
        return {"psnr": self.psnr, "ssim": self.ssim, "lpips": self.lpips}


ZERO = Prediction(0.0, 0.0, 0.0)


def select(predictions: list[tuple[str, Prediction]]) -> str | None:
    """Name of the tool candidate to execute, or None to abstain.

    `predictions` lists the tool candidates in pool order (the step input is not in it). Ties in
    dPSNR keep the pool order.
    """
    eligible = [(name, p) for name, p in predictions if p.eligible]
    if not eligible:
        return None
    eligible.sort(key=lambda item: item[1].psnr, reverse=True)
    name, best = eligible[0]
    return name if best.psnr > 0.0 else None


def load_member(path: Path):
    """One scorer member from its safetensors file: (head, x_mean, x_std, target_scales)."""
    import torch.nn as nn
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    if int(meta.get("pair_dim", PAIR_DIM)) != PAIR_DIM:
        raise ValueError(f"{path}: pair_dim {meta.get('pair_dim')} != {PAIR_DIM}")
    if meta.get("head_order", "u_psnr,u_ssim,u_lpips") != "u_psnr,u_ssim,u_lpips":
        raise ValueError(f"{path}: unexpected head order {meta.get('head_order')!r}")
    hidden = int(meta.get("hidden", 256))
    head = nn.Sequential(nn.Linear(PAIR_DIM, hidden), nn.GELU(), nn.Linear(hidden, 3))
    head.load_state_dict({k[len("head."):]: v for k, v in tensors.items()
                          if k.startswith("head.")}, strict=True)
    return (head.eval(), tensors["x_mean"].float(), tensors["x_std"].float(),
            tensors["target_scales"].float())


class Scorer:
    """Seven-member scorer over frozen DINOv3 features.

    `encoder` maps an image path to (3088, 8, 8) features; it defaults to ImageEncoder, which
    needs the DINOv3 code and weights. Tests may pass their own encoder.
    """

    def __init__(self, member_paths: list[Path], *, device: str = "cuda",
                 dinov3_repo: Path | None = None, dinov3_weights: Path | None = None,
                 encoder: Callable[[Path], np.ndarray] | None = None) -> None:
        import torch

        if len(member_paths) == 0:
            raise ValueError("the scorer needs its member files (weights/scorer/member_*.safetensors)")
        self.torch = torch
        self.device = device
        self.members = []
        for p in member_paths:
            head, x_mean, x_std, scales = load_member(Path(p))
            self.members.append((head.to(device), x_mean, x_std, scales))
        if encoder is None:
            if dinov3_repo is None or dinov3_weights is None:
                raise ValueError("pass dinov3_repo and dinov3_weights, or an encoder")
            encoder = ImageEncoder(dinov3_repo, dinov3_weights, device=device)
        self.encoder = encoder
        self._cache: dict[str, np.ndarray] = {}

    def _encode(self, path: Path) -> np.ndarray:
        key = str(path)
        if key not in self._cache:
            if len(self._cache) > 16:
                # A step's candidates fit well under this; the cap only bounds the memory.
                self._cache.clear()
            self._cache[key] = self.encoder(Path(path))
        return self._cache[key]

    def predict(self, step_input: Path, candidate: Path) -> Prediction:
        torch = self.torch
        raw = torch.from_numpy(pair_features(self._encode(step_input), self._encode(candidate)))
        outs = []
        with torch.no_grad():
            for head, x_mean, x_std, scales in self.members:
                x = ((raw - x_mean) / x_std).to(self.device)
                outs.append(head(x).cpu() * scales)
        out = torch.stack(outs).mean(dim=0)
        pred = Prediction(float(out[0]), float(out[1]), float(out[2]))
        if not all(math.isfinite(v) for v in (pred.psnr, pred.ssim, pred.lpips)):
            raise ValueError(f"non-finite scorer prediction for {candidate}: {pred}")
        return pred
