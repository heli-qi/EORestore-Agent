"""Restormer_h, Restormer_n, Restormer_b, Restormer_l: single-degradation Restormer specialists.

    python tools/restormer/infer.py --task {haze,noise,blur,dark} --input DIR --output DIR

The architecture is restormer_arch.py from swz30/Restormer (commit 68dc6ac, MIT, see
LICENSE.Restormer.md); the weights are weights/restormer/Restormer_<h|n|b|l>.safetensors. Every
image in the input folder is restored and written to the output folder as <name>.png.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from restormer_arch import Restormer  # noqa: E402

WEIGHTS = Path(os.environ.get("EORESTORE_WEIGHTS", HERE.parents[1] / "weights")) / "restormer"
FILES = {"haze": "Restormer_h.safetensors", "noise": "Restormer_n.safetensors",
         "blur": "Restormer_b.safetensors", "dark": "Restormer_l.safetensors"}
EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def build_net(task: str, device: str) -> torch.nn.Module:
    net = Restormer(dim=48, num_blocks=[4, 6, 6, 8], num_refinement_blocks=4,
                    heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
                    LayerNorm_type="BiasFree")
    net.load_state_dict(load_file(str(WEIGHTS / FILES[task])), strict=True)
    return net.eval().to(device)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(FILES))
    ap.add_argument("--input", required=True, help="folder of images (top level only)")
    ap.add_argument("--output", required=True, help="folder for the restored PNGs")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = build_net(a.task, device)
    os.makedirs(a.output, exist_ok=True)
    names = sorted(f for f in os.listdir(a.input)
                   if f.lower().endswith(EXTS) and os.path.isfile(os.path.join(a.input, f)))
    if not names:
        raise SystemExit(f"no images in {a.input}")
    for name in names:
        bgr = cv2.imread(os.path.join(a.input, name))
        if bgr is None:
            raise SystemExit(f"unreadable image: {name}")
        x = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).float().div_(255.0)
        x = x.permute(2, 0, 1).unsqueeze(0).to(device)
        h, w = x.shape[2], x.shape[3]
        ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        if ph or pw:
            x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16,
                                             enabled=device == "cuda"):
            y = net(x)
        y = y.float().clamp_(0, 1)[:, :, :h, :w].squeeze(0).permute(1, 2, 0).cpu().numpy()
        out_path = os.path.join(a.output, f"{os.path.splitext(name)[0]}.png")
        cv2.imwrite(out_path, cv2.cvtColor((y * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
    print(f"[restormer {a.task}] {len(names)} image(s) written to {a.output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
