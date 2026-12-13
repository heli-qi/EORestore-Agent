import argparse
import glob
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM = Path(os.environ.get("EORESTORE_THIRD_PARTY", ROOT / "third_party")) / "RSDformer-GRSL2024"
WEIGHTS = Path(os.environ.get("EORESTORE_WEIGHTS", ROOT / "weights")) / "third_party" / "rsdformer"
if not UPSTREAM.is_dir():
    raise SystemExit(f"{UPSTREAM} not found; run scripts/setup_third_party.sh")
sys.path.insert(0, str(UPSTREAM))

from RSDformer import RSDformer


def parse_args():
    default_pretrain = str(WEIGHTS / "thick_haze.pth")
    parser = argparse.ArgumentParser(description="RSDformer inference wrapper for EORestore-Agent")
    parser.add_argument("--input", type=str, required=True, help="Input image file or folder")
    parser.add_argument("--output", type=str, default="outputs", help="Output image folder")
    parser.add_argument("--pretrain", type=str, default=default_pretrain, help="Path to pretrained RSDformer")
    parser.add_argument(
        "--tile_size",
        type=int,
        default=128,
        help="Tile size for large images (official Test.py default: 128).",
    )
    parser.add_argument("--tile_overlap", type=int, default=32, help="Tile overlap")
    parser.add_argument(
        "--pad_to_multiple",
        type=int,
        choices=(0, 1),
        default=0,
        help="Set 1 to reflect-pad input to a multiple of 8 before tiling; 0 matches official Test.py behavior.",
    )
    parser.add_argument("--suffix", type=str, default="_dehazed", help="Output filename suffix")
    return parser.parse_args()


def _collect_images(input_path):
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    if os.path.isfile(input_path):
        if os.path.splitext(input_path)[1].lower() in exts:
            return [input_path]
        return []
    files = []
    for ext in ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff", "*.webp"]:
        files.extend(glob.glob(os.path.join(input_path, ext)))
        files.extend(glob.glob(os.path.join(input_path, ext.upper())))
    return sorted(set(files))


def _run_model(model, tensor):
    out = model(tensor)
    if isinstance(out, (list, tuple)):
        out = out[0]
    return out


def _pad_to_multiple(tensor, multiple=8):
    h, w = tensor.shape[2:]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return tensor, 0, 0
    tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")
    return tensor, pad_h, pad_w


# [src] Test.py:L50-L59
def _get_tile_scoremap(h, w, device):
    """Distance-weighted score map aligned with the original author's get_scoremap(is_mean=False).

    Pixels closer to the patch center receive higher weight (1/sqrt(dist^2 + eps)),
    producing smooth blending in tile overlap regions.
    """
    center_h = h / 2
    center_w = w / 2
    ys = torch.arange(h, dtype=torch.float64, device=device)
    xs = torch.arange(w, dtype=torch.float64, device=device)
    dy = ys - center_h  # (h,)
    dx = xs - center_w  # (w,)
    dist_sq = dy[:, None] ** 2 + dx[None, :] ** 2  # (h, w)
    score = 1.0 / torch.sqrt(dist_sq + 1e-3)
    return score.float()  # (h, w), cast back to float32


def _forward_tiled(model, image, tile_size, tile_overlap):
    b, c, h, w = image.shape
    if tile_size is None or tile_size <= 0 or max(h, w) <= tile_size:
        out = _run_model(model, image)
        return out[..., :h, :w]

    tile = min(tile_size, h, w)
    tile = tile - (tile % 8)
    if tile <= 0:
        out = _run_model(model, image)
        return out[..., :h, :w]

    stride = max(tile - tile_overlap, 1)
    h_idx_list = list(range(0, max(h - tile, 0), stride)) + [h - tile]
    w_idx_list = list(range(0, max(w - tile, 0), stride)) + [w - tile]

    merged = torch.zeros((b, c, h, w), device=image.device, dtype=image.dtype)
    weight = torch.zeros_like(merged)

    for h_idx in h_idx_list:
        for w_idx in w_idx_list:
            patch = image[..., h_idx:h_idx + tile, w_idx:w_idx + tile]
            out_patch = _run_model(model, patch)
            score = _get_tile_scoremap(tile, tile, image.device)
            merged[..., h_idx:h_idx + tile, w_idx:w_idx + tile].add_(out_patch * score)
            weight[..., h_idx:h_idx + tile, w_idx:w_idx + tile].add_(score)

    return merged.div_(weight)


def run_inference(input_dir, output_dir, pretrain, tile_size=128, tile_overlap=32, pad_to_multiple=0, suffix="_dehazed"):
    os.makedirs(output_dir, exist_ok=True)

    image_paths = _collect_images(str(input_dir))
    if not image_paths:
        raise SystemExit(f"No images found in {input_dir}")

    if not os.path.exists(pretrain):
        raise FileNotFoundError(f"Pretrained checkpoint not found: {pretrain}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = RSDformer().to(device).eval()
    model.load_state_dict(torch.load(pretrain, map_location=device))

    total = len(image_paths)
    with torch.no_grad():
        for idx, path in enumerate(image_paths):
            name = os.path.basename(path)
            stem, _ = os.path.splitext(name)
            save_path = os.path.join(output_dir, f"{stem}{suffix}.png")
            print(f"[{idx + 1}/{total}] Processing: {name}")
            try:
                with Image.open(path) as image:
                    image_rgb = image.convert("RGB")
                    tensor = TF.to_tensor(image_rgb).unsqueeze(0).to(device)
                h, w = tensor.shape[2:]
                if pad_to_multiple:
                    tensor, _, _ = _pad_to_multiple(tensor, multiple=8)

                restored = _forward_tiled(model, tensor, tile_size, tile_overlap)
                restored = restored[..., :h, :w]
                restored = torch.clamp(restored, 0, 1)

                output = restored[0].permute(1, 2, 0).cpu().numpy()
                output = (output * 255.0).round().astype(np.uint8)
                output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
                cv2.imwrite(save_path, output)
            except Exception as exc:
                raise SystemExit(f"Error processing {name}: {exc}") from exc

    summary = {
        "tool": "rsdformer",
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
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        pad_to_multiple=args.pad_to_multiple,
        suffix=args.suffix,
    )


if __name__ == "__main__":
    main()
