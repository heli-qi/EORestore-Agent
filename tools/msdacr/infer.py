"""MSDA-CR (Yu et al., 2022), as implemented and trained in DDPM-Enhancement-for-Cloud-Removal
(Sui et al., 2024): the cloud-removal network alone, with the RICE2 weights mdsa2.pth. No diffusion
sampling is run.

    python tools/msdacr/infer.py --input DIR --output DIR

The network runs at 256 x 256: each image is resized to 256 x 256 (bicubic), restored and resized
back to its original size (bicubic). The upstream code comes from third_party/, the weights from
weights/third_party/msdacr/.
"""
import argparse
import glob
import os
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM = Path(os.environ.get("EORESTORE_THIRD_PARTY", ROOT / "third_party")) / "DDPM-Enhancement-for-Cloud-Removal"
WEIGHTS = Path(os.environ.get("EORESTORE_WEIGHTS", ROOT / "weights")) / "third_party" / "msdacr"
if not UPSTREAM.is_dir():
    raise SystemExit(f"{UPSTREAM} not found; run scripts/setup_third_party.sh")
sys.path.insert(0, str(UPSTREAM))

from guided_diffusion.cloudnet.mdsa.model import Generate_quarter  # noqa: E402

IMAGE_SIZE = 256


def parse_args():
    parser = argparse.ArgumentParser(description="MSDA-CR cloud removal")
    parser.add_argument("--input", type=str, required=True, help="Input image folder")
    parser.add_argument("--output", type=str, required=True, help="Output image folder")
    parser.add_argument("--pretrain", type=str, default=str(WEIGHTS / "mdsa2.pth"),
                        help="MSDA-CR checkpoint (RICE2)")
    return parser.parse_args()


def _collect_images(input_dir):
    exts = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff", "*.webp"]
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(input_dir, ext)))
        files.extend(glob.glob(os.path.join(input_dir, ext.upper())))
    return sorted(set(files))


def _unwrap_checkpoint(ckpt):
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model", "params", "net", "ema"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    if not isinstance(ckpt, dict):
        raise TypeError("Unsupported checkpoint format for MSDA-CR.")
    if ckpt and next(iter(ckpt)).startswith("module."):
        ckpt = OrderedDict((k[7:], v) for k, v in ckpt.items())
    return ckpt


def _preprocess_image(path, image_size, device):
    image = Image.open(path).convert("RGB")
    orig_w, orig_h = image.size
    if image_size > 0:
        resized = image.resize((image_size, image_size), Image.BICUBIC)
    else:
        resized = image
    arr = np.asarray(resized, dtype=np.float32)
    arr_real = arr / 127.5 - 1.0
    arr_prev = arr / 255.0
    low_res = torch.from_numpy(arr_real).permute(2, 0, 1).unsqueeze(0).to(device)
    previous = torch.from_numpy(arr_prev).permute(2, 0, 1).unsqueeze(0).to(device)
    return low_res, previous, (orig_w, orig_h)


def _extract_tensor_output(output):
    if torch.is_tensor(output):
        return output
    if isinstance(output, (list, tuple)):
        for item in output:
            if torch.is_tensor(item) and item.ndim >= 4:
                return item
    raise TypeError(f"Unsupported model output type: {type(output)}")


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)
    image_paths = _collect_images(args.input)
    if not image_paths:
        raise SystemExit(f"No images found in {args.input}")
    if not os.path.exists(args.pretrain):
        raise FileNotFoundError(f"Checkpoint not found: {args.pretrain}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = Generate_quarter(height=3, width=6, num_dense_layer=4, growth_rate=16).to(device).eval()
    model.load_state_dict(_unwrap_checkpoint(torch.load(args.pretrain, map_location="cpu")), strict=True)

    with torch.no_grad():
        for path in image_paths:
            stem, _ = os.path.splitext(os.path.basename(path))
            _, previous, original_size = _preprocess_image(path, IMAGE_SIZE, device)
            sample = _extract_tensor_output(model(previous))
            sample = torch.clamp(sample, 0.0, 1.0)
            image = sample[0].permute(1, 2, 0).cpu().numpy()
            image = (image * 255.0).round().astype(np.uint8)
            if original_size is not None:
                image = np.asarray(Image.fromarray(image).resize(original_size, Image.BICUBIC))
            Image.fromarray(image).save(os.path.join(args.output, f"{stem}.png"))
    print(f"Done! {len(image_paths)} image(s) saved to: {args.output}")


if __name__ == "__main__":
    main()
