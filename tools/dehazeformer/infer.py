import argparse
import json
import os
import shutil
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM = Path(os.environ.get("EORESTORE_THIRD_PARTY", ROOT / "third_party")) / "DehazeFormer"
WEIGHTS = Path(os.environ.get("EORESTORE_WEIGHTS", ROOT / "weights")) / "third_party" / "dehazeformer"
if not UPSTREAM.is_dir():
    raise SystemExit(f"{UPSTREAM} not found; run scripts/setup_third_party.sh")
sys.path.insert(0, str(UPSTREAM))

from datasets.loader import SingleLoader
import models as _dehazeformer_models
from utils import chw_to_hwc, write_img


def parse_args():
    default_pretrain = str(WEIGHTS / "dehazeformer-m.pth")
    parser = argparse.ArgumentParser(description="DehazeFormer inference wrapper for EORestore-Agent")
    parser.add_argument("--input", type=str, required=True, help="Input image file or folder")
    parser.add_argument("--output", type=str, default="outputs", help="Output image folder")
    parser.add_argument("--pretrain", type=str, default=default_pretrain, help="Path to pretrained model")
    parser.add_argument("--model", type=str, default="dehazeformer-m", help="Model variant name")
    parser.add_argument(
        "--tile_size",
        type=int,
        default=0,
        help="Tile size for large images. Set 0 to disable tiling (official test behavior).",
    )
    parser.add_argument("--tile_overlap", type=int, default=32, help="Tile overlap")
    parser.add_argument("--num_workers", type=int, default=0, help="Dataloader workers")
    return parser.parse_args()


def _unwrap_checkpoint(ckpt):
    if isinstance(ckpt, dict) and "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        ckpt = ckpt["state_dict"]
    if not isinstance(ckpt, dict):
        raise TypeError("Unsupported checkpoint format for DehazeFormer.")
    if ckpt and next(iter(ckpt)).startswith("module."):
        ckpt = OrderedDict((k[7:], v) for k, v in ckpt.items())
    return ckpt


def _forward_tiled(model, image, tile_size, tile_overlap):
    b, c, h, w = image.shape
    if tile_size is None or max(h, w) <= tile_size:
        out = model(image)
        return out[0] if isinstance(out, (tuple, list)) else out

    tile = min(tile_size, h, w)
    tile = tile - (tile % 8)
    if tile <= 0:
        out = model(image)
        return out[0] if isinstance(out, (tuple, list)) else out

    stride = max(tile - tile_overlap, 1)
    h_idx_list = list(range(0, h - tile, stride)) + [h - tile]
    w_idx_list = list(range(0, w - tile, stride)) + [w - tile]

    merged = torch.zeros((b, c, h, w), device=image.device, dtype=image.dtype)
    weight = torch.zeros_like(merged)

    for h_idx in h_idx_list:
        for w_idx in w_idx_list:
            patch = image[..., h_idx:h_idx + tile, w_idx:w_idx + tile]
            out_patch = model(patch)
            out_patch = out_patch[0] if isinstance(out_patch, (tuple, list)) else out_patch
            out_mask = torch.ones_like(out_patch)
            merged[..., h_idx:h_idx + tile, w_idx:w_idx + tile].add_(out_patch)
            weight[..., h_idx:h_idx + tile, w_idx:w_idx + tile].add_(out_mask)

    return merged.div_(weight)


def run_inference(input_dir, output_dir, pretrain, model_name="dehazeformer-m", tile_size=0, tile_overlap=32, num_workers=0):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    factory_name = model_name.replace("-", "_")
    if not hasattr(_dehazeformer_models, factory_name):
        raise ValueError(f"Unknown DehazeFormer model: {model_name} (resolved to {factory_name})")
    model = getattr(_dehazeformer_models, factory_name)()
    state_dict = _unwrap_checkpoint(torch.load(pretrain, map_location=device))
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()

    _tmp_dir = None
    loader_dir = str(input_dir)
    if os.path.isfile(input_dir):
        _tmp_dir = tempfile.mkdtemp(prefix="dehazeformer_single_")
        shutil.copy2(input_dir, os.path.join(_tmp_dir, os.path.basename(input_dir)))
        loader_dir = _tmp_dir

    dataset = SingleLoader(loader_dir)
    if len(dataset) == 0:
        if _tmp_dir:
            shutil.rmtree(_tmp_dir, ignore_errors=True)
        raise SystemExit(f"No images found in {input_dir}")
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    with torch.no_grad():
        for idx, batch in enumerate(loader):
            filename = batch["filename"][0]
            stem, _ = os.path.splitext(filename)
            save_path = os.path.join(output_dir, f"{stem}_dehazed.png")
            print(f"[{idx + 1}/{len(loader)}] Processing: {filename}")
            try:
                input_tensor = batch["img"].to(device)
                restored = _forward_tiled(model, input_tensor, tile_size, tile_overlap)
                output = torch.clamp(restored, -1, 1) * 0.5 + 0.5
                out_img = chw_to_hwc(output.detach().cpu().squeeze(0).numpy())
                write_img(save_path, out_img)
            except Exception as exc:
                raise SystemExit(f"Error processing {filename}: {exc}") from exc

    if _tmp_dir:
        shutil.rmtree(_tmp_dir, ignore_errors=True)

    summary = {
        "tool": "dehazeformer",
        "checkpoint": str(pretrain),
        "input": str(input_dir),
        "output": str(output_dir),
        "device": str(device),
        "model_variant": model_name,
        "num_processed": len(dataset),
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
        model_name=args.model,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
