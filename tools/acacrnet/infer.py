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
UPSTREAM = Path(os.environ.get("EORESTORE_THIRD_PARTY", ROOT / "third_party")) / "ACA-CRNet"
WEIGHTS = Path(os.environ.get("EORESTORE_WEIGHTS", ROOT / "weights")) / "third_party" / "acacrnet"
if not UPSTREAM.is_dir():
    raise SystemExit(f"{UPSTREAM} not found; run scripts/setup_third_party.sh")
sys.path.insert(0, str(UPSTREAM))

from models.ACA_CRNet import ACA_CRNet


def parse_args():
    default_pretrain = WEIGHTS / "rice2.pth"
    parser = argparse.ArgumentParser(description="ACA-CRNet inference wrapper for EORestore-Agent")
    parser.add_argument("--input", type=str, required=True, help="Input image folder")
    parser.add_argument("--output", type=str, default="outputs", help="Output image folder")
    parser.add_argument("--pretrain", type=str, default=str(default_pretrain), help="Path to pretrained ACA-CRNet")
    parser.add_argument("--alpha", type=float, default=0.1, help="Residual scaling in ACA-CRNet")
    parser.add_argument("--num_layers", type=int, default=16, help="Number of residual layers")
    parser.add_argument("--feature_sizes", type=int, default=256, help="Feature channels")
    parser.add_argument("--tile_size", type=int, default=256, help="Tile size for memory-safe inference")
    parser.add_argument("--tile_overlap", type=int, default=32, help="Tile overlap")
    parser.add_argument("--suffix", type=str, default="", help="Output filename suffix (empty: the input file name)")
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
        for key in ("state_dict", "model", "params", "net"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    if not isinstance(ckpt, dict):
        raise TypeError("Unsupported checkpoint format for ACA-CRNet.")
    # Handle top-level DataParallel prefix: "module.X" -> "X"
    if ckpt and next(iter(ckpt)).startswith("module."):
        ckpt = OrderedDict((k[7:], v) for k, v in ckpt.items())
    # Handle nested DataParallel prefix: "net.module.X" -> "net.X"
    # This happens when ACA_CRNet was trained with gpu_ids=[0] (init_net wraps self.net in DataParallel)
    elif ckpt and any(".module." in k for k in ckpt):
        ckpt = OrderedDict((k.replace(".module.", "."), v) for k, v in ckpt.items())
    return ckpt


def _run_model(model, tensor):
    return torch.tanh(model(tensor))


def _forward_tiled(model, image, tile_size, tile_overlap):
    b, c, h, w = image.shape
    if tile_size is None or tile_size <= 0 or max(h, w) <= tile_size:
        return _run_model(model, image)

    tile = min(tile_size, h, w)
    stride = max(tile - tile_overlap, 1)
    h_idx_list = list(range(0, max(h - tile, 0), stride)) + [h - tile]
    w_idx_list = list(range(0, max(w - tile, 0), stride)) + [w - tile]

    merged = torch.zeros((b, c, h, w), device=image.device, dtype=image.dtype)
    weight = torch.zeros_like(merged)
    for h_idx in h_idx_list:
        for w_idx in w_idx_list:
            patch = image[..., h_idx:h_idx + tile, w_idx:w_idx + tile]
            out_patch = _run_model(model, patch)
            merged[..., h_idx:h_idx + tile, w_idx:w_idx + tile].add_(out_patch)
            weight[..., h_idx:h_idx + tile, w_idx:w_idx + tile].add_(1.0)
    return merged.div_(weight)


def run_inference(input_dir, output_dir, pretrain, alpha=0.1, num_layers=16,
                  feature_sizes=256, tile_size=256, tile_overlap=32, suffix="_cloudremoved"):
    os.makedirs(output_dir, exist_ok=True)

    image_paths = _collect_images(str(input_dir))
    if not image_paths:
        raise SystemExit(f"No images found in {input_dir}")

    if not os.path.exists(pretrain):
        raise FileNotFoundError(f"Pretrained checkpoint not found: {pretrain}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = ACA_CRNet(
        in_channels=3,
        out_channels=3,
        alpha=alpha,
        num_layers=num_layers,
        feature_sizes=feature_sizes,
        gpu_ids=[],
    )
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

                image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                tensor = torch.from_numpy(np.transpose(image_rgb, (2, 0, 1))).unsqueeze(0).to(device)
                tensor = tensor * 2.0 - 1.0

                restored = _forward_tiled(model, tensor, tile_size, tile_overlap)
                restored = torch.clamp((restored + 1.0) * 0.5, 0.0, 1.0)

                output = restored[0].permute(1, 2, 0).cpu().numpy()
                output = (output * 255.0).round().astype(np.uint8)
                output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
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
        alpha=args.alpha,
        num_layers=args.num_layers,
        feature_sizes=args.feature_sizes,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        suffix=args.suffix,
    )


if __name__ == "__main__":
    main()
