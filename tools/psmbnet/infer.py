import argparse
import glob
import json
import math
import os
import sys
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM = Path(os.environ.get("EORESTORE_THIRD_PARTY", ROOT / "third_party")) / "PSMB-Net"
WEIGHTS = Path(os.environ.get("EORESTORE_WEIGHTS", ROOT / "weights")) / "third_party" / "psmbnet"
if not UPSTREAM.is_dir():
    raise SystemExit(f"{UPSTREAM} not found; run scripts/setup_third_party.sh")
sys.path.insert(0, str(UPSTREAM))
PSBDN_DIR = UPSTREAM / "PSBDN"
sys.path.insert(0, str(PSBDN_DIR))

from PSBDN.Model import Base_Model
from PSBDN.Model_util import padding_image


def parse_args():
    default_pretrain = WEIGHTS / "epoch_1542_27.47_0.946_moderate.pkl"
    parser = argparse.ArgumentParser(description="PSMB-Net inference wrapper for EORestore-Agent")
    parser.add_argument("--input", type=str, required=True, help="Input image file or folder")
    parser.add_argument("--output", type=str, default="outputs", help="Output image folder")
    parser.add_argument(
        "--pretrain",
        type=str,
        default=str(default_pretrain),
        help="Path to pretrained model (.pkl/.pth)",
    )
    parser.add_argument("--suffix", type=str, default="_dehazed", help="Output filename suffix")
    parser.add_argument("--use_bn", action="store_true", help="Enable BatchNorm variant")
    return parser.parse_args()


def _collect_images(input_path):
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    if os.path.isfile(input_path):
        if os.path.splitext(input_path)[1].lower() in exts:
            return [input_path]
        return []
    files = []
    for ext in ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"]:
        files.extend(glob.glob(os.path.join(input_path, ext)))
        files.extend(glob.glob(os.path.join(input_path, ext.upper())))
    return sorted(set(files))


def _unwrap_checkpoint(ckpt):
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model", "params"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    if not isinstance(ckpt, dict):
        raise TypeError("Unsupported checkpoint format for PSMB-Net.")
    if ckpt and next(iter(ckpt)).startswith("module."):
        ckpt = OrderedDict((k[7:], v) for k, v in ckpt.items())
    return ckpt


def _save_tensor_as_image(tensor, save_path):
    img = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    img = np.clip(img, 0.0, 1.0)
    img = (img * 255.0).round().astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(save_path, img)


def run_inference(input_dir, output_dir, pretrain, suffix="_dehazed", use_bn=False):
    os.makedirs(output_dir, exist_ok=True)

    image_paths = _collect_images(str(input_dir))
    if not image_paths:
        raise SystemExit(f"No images found in {input_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = Base_Model(bn=use_bn).to(device)
    state_dict = _unwrap_checkpoint(torch.load(pretrain, map_location=device))
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    to_tensor = transforms.ToTensor()
    with torch.no_grad():
        total = len(image_paths)
        for idx, path in enumerate(image_paths):
            name = os.path.basename(path)
            stem, _ = os.path.splitext(name)
            save_path = os.path.join(output_dir, f"{stem}{suffix}.png")
            print(f"[{idx + 1}/{total}] Processing: {name}")
            try:
                image = Image.open(path).convert("RGB")
                hazy = to_tensor(image).unsqueeze(0).to(device)

                h, w = hazy.shape[2], hazy.shape[3]
                max_h = int(math.ceil(h / 4.0)) * 4
                max_w = int(math.ceil(w / 4.0)) * 4
                hazy, left, right, top, bottom = padding_image(hazy, max_h, max_w)

                output = model(hazy)
                output = output[:, :, top:bottom, left:right]
                output = torch.clamp(output, 0, 1)
                _save_tensor_as_image(output, save_path)
            except Exception as exc:
                raise SystemExit(f"Error processing {name}: {exc}") from exc

    summary = {
        "tool": "psmbnet",
        "checkpoint": str(pretrain),
        "input": str(input_dir),
        "output": str(output_dir),
        "device": str(device),
        "num_processed": total,
    }
    Path(output_dir, "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Done! Results saved to: {output_dir}")


def main():
    args = parse_args()
    run_inference(
        input_dir=args.input,
        output_dir=args.output,
        pretrain=args.pretrain,
        suffix=args.suffix,
        use_bn=args.use_bn,
    )


if __name__ == "__main__":
    main()
