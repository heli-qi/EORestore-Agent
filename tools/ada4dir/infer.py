"""Ada4DIR_h, Ada4DIR_n, Ada4DIR_b, Ada4DIR_l: single-degradation Ada4DIR specialists.

    python tools/ada4dir/infer.py --task {haze,noise,blur,dark} --input DIR --output DIR

The model definition is that of Ada4DIR (Lihe et al., 2025): models/Ada4DIR_arch.py and
models/utils/ of https://github.com/colacomo/Ada4DIR, which scripts/setup_third_party.sh checks
out into third_party/Ada4DIR. The weights are weights/ada4dir/Ada4DIR_<h|n|b|l>.safetensors; each
one routes the image through the branch of its degradation type. Every image in the input folder
is written to the output folder under its name.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
UPSTREAM = Path(os.environ.get("EORESTORE_THIRD_PARTY", HERE.parents[1] / "third_party")) / "Ada4DIR"
if not (UPSTREAM / "models" / "Ada4DIR_arch.py").is_file():
    raise SystemExit(f"{UPSTREAM} has no models/Ada4DIR_arch.py; run scripts/setup_third_party.sh")
sys.path.insert(0, str(UPSTREAM))
from models.Ada4DIR_arch import Ada4DIR_d  # noqa: E402

WEIGHTS = Path(os.environ.get("EORESTORE_WEIGHTS", HERE.parents[1] / "weights")) / "ada4dir"
FILES = {"haze": "Ada4DIR_h.safetensors", "noise": "Ada4DIR_n.safetensors",
         "blur": "Ada4DIR_b.safetensors", "dark": "Ada4DIR_l.safetensors"}
ROUTE = {"haze": "dehaze", "noise": "denoise", "blur": "deblur", "dark": "dedark"}
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def pad_img(x, patch_size):
    _, _, h, w = x.size()
    mod_pad_h = (patch_size - h % patch_size) % patch_size
    mod_pad_w = (patch_size - w % patch_size) % patch_size
    x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
    return x


def read_image(path: Path) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"unreadable image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(np.transpose(image, (2, 0, 1))).unsqueeze(0)
    return tensor * 2.0 - 1.0


def write_image(path: Path, tensor: torch.Tensor) -> None:
    image = tensor.squeeze(0).detach().cpu().clamp_(0, 1).permute(1, 2, 0).numpy()
    image = (image * 255.0).round().astype(np.uint8)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), image)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(FILES))
    ap.add_argument("--input", required=True, help="folder of images (top level only)")
    ap.add_argument("--output", required=True, help="folder for the restored images")
    a = ap.parse_args()

    inputs = sorted(p for p in Path(a.input).iterdir() if p.is_file() and p.suffix.lower() in EXTS)
    if not inputs:
        raise SystemExit(f"no images in {a.input}")
    out_dir = Path(a.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Ada4DIR_d().to(device)
    model.load_state_dict(load_file(str(WEIGHTS / FILES[a.task])), strict=True)
    model.eval()
    with torch.no_grad():
        for path in inputs:
            tensor = read_image(path).to(device)
            h, w = tensor.shape[2:]
            tensor = pad_img(tensor, model.patch_size if hasattr(model, "patch_size") else 16)
            restored = model(tensor, degra_type=ROUTE[a.task], epoch=0)
            restored = restored.clamp_(-1, 1)[:, :, :h, :w]
            restored = restored * 0.5 + 0.5
            write_image(out_dir / path.name, restored)
    print(f"[ada4dir {a.task}] {len(inputs)} image(s) written to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
