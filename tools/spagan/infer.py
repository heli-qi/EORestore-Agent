import argparse
import glob
import os
import sys
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM = Path(os.environ.get("EORESTORE_THIRD_PARTY", ROOT / "third_party")) / "SpA-GAN_for_cloud_removal"
WEIGHTS = Path(os.environ.get("EORESTORE_WEIGHTS", ROOT / "weights")) / "third_party" / "spagan"
if not UPSTREAM.is_dir():
    raise SystemExit(f"{UPSTREAM} not found; run scripts/setup_third_party.sh")
sys.path.insert(0, str(UPSTREAM))

from models.gen.SPANet import Generator


def parse_args():
    default_pretrain = WEIGHTS / "gen_model_epoch_200.pth"
    parser = argparse.ArgumentParser(description="SpA-GAN inference wrapper for EORestore-Agent")
    parser.add_argument("--input", type=str, required=True, help="Input image folder")
    parser.add_argument("--output", type=str, default="outputs", help="Output image folder")
    parser.add_argument("--pretrain", type=str, default=str(default_pretrain), help="Path to pretrained SpA-GAN generator")
    parser.add_argument("--suffix", type=str, default="", help="Output filename suffix (empty: the input file name)")
    return parser.parse_args()


def _collect_images(input_dir):
    exts = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"]
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(input_dir, ext)))
        files.extend(glob.glob(os.path.join(input_dir, ext.upper())))
    return sorted(set(files))


def _unwrap_checkpoint(ckpt):
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model", "gen", "params"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    if not isinstance(ckpt, dict):
        raise TypeError("Unsupported checkpoint format for SpA-GAN.")
    if ckpt and next(iter(ckpt)).startswith("module."):
        ckpt = OrderedDict((k[7:], v) for k, v in ckpt.items())
    return ckpt


def run_inference(input_dir, output_dir, pretrain, suffix="_cloudremoved"):
    os.makedirs(output_dir, exist_ok=True)

    image_paths = _collect_images(str(input_dir))
    if not image_paths:
        raise SystemExit(f"No images found in {input_dir}")

    if not os.path.exists(pretrain):
        raise FileNotFoundError(f"Pretrained checkpoint not found: {pretrain}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = Generator(gpu_ids=[])
    state_dict = _unwrap_checkpoint(torch.load(pretrain, map_location=device))
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()

    total = len(image_paths)
    with torch.no_grad():
        for idx, path in enumerate(image_paths):
            name = os.path.basename(path)
            stem, _ = os.path.splitext(name)
            save_path = os.path.join(output_dir, f"{stem}{suffix}.png")
            print(f"[{idx + 1}/{total}] Processing: {name}")
            try:
                image_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
                if image_bgr is None:
                    raise ValueError("Unable to read input image.")

                image = image_bgr.astype(np.float32) / 255.0
                tensor = torch.from_numpy(np.transpose(image, (2, 0, 1))).unsqueeze(0).to(device)

                _, output = model(tensor)
                output = torch.clamp(output, 0, 1)[0].permute(1, 2, 0).cpu().numpy()
                output = (output * 255.0).round().astype(np.uint8)
                cv2.imwrite(save_path, output)
            except Exception as exc:
                raise SystemExit(f"Error processing {name}: {exc}") from exc

    print(f"Done! Results saved to: {output_dir}")


def main():
    args = parse_args()
    run_inference(
        input_dir=args.input,
        output_dir=args.output,
        pretrain=args.pretrain,
        suffix=args.suffix,
    )


if __name__ == "__main__":
    main()
