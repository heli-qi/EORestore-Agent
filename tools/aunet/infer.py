import argparse
import glob
import json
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
UPSTREAM = Path(os.environ.get("EORESTORE_THIRD_PARTY", ROOT / "third_party")) / "Dehazing_Network_AU-Net"
WEIGHTS = Path(os.environ.get("EORESTORE_WEIGHTS", ROOT / "weights")) / "third_party" / "aunet"
if not UPSTREAM.is_dir():
    raise SystemExit(f"{UPSTREAM} not found; run scripts/setup_third_party.sh")
sys.path.insert(0, str(UPSTREAM))

from model import thin_model


def parse_args():
    default_pretrain = WEIGHTS / "thin_model_350.pth"
    parser = argparse.ArgumentParser(description="AU-Net inference wrapper for EORestore-Agent")
    parser.add_argument("--input", type=str, required=True, help="Input image file or folder")
    parser.add_argument("--output", type=str, default="outputs", help="Output image folder")
    parser.add_argument(
        "--pretrain",
        type=str,
        default=str(default_pretrain),
        help="Path to pretrained AU-Net checkpoint",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="thin_model",
        choices=["thin_model", "thin"],
        help="AU-Net model variant. Only thin_model is currently available.",
    )
    parser.add_argument("--suffix", type=str, default="_dehazed", help="Output filename suffix")
    parser.add_argument(
        "--pad_multiple",
        type=int,
        default=16,
        help="Reflect-pad inputs to a multiple of this value before inference.",
    )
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
        for key in ("state_dict", "model", "params", "net", "netG"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    if not isinstance(ckpt, dict):
        raise TypeError("Unsupported checkpoint format for AU-Net.")
    if ckpt and next(iter(ckpt)).startswith("module."):
        ckpt = OrderedDict((k[7:], v) for k, v in ckpt.items())
    return ckpt


def _build_model(model_name):
    if model_name in {"thin_model", "thin"}:
        return thin_model()
    raise ValueError(f"Unsupported AU-Net model variant: {model_name}")


def _pad_to_multiple(tensor, multiple):
    if multiple <= 1:
        return tensor, tensor.shape[-2], tensor.shape[-1]
    h, w = tensor.shape[-2:]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return tensor, h, w
    padded = torch.nn.functional.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")
    return padded, h, w


def _save_tensor_as_image(tensor, save_path):
    img = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    img = np.clip(img, 0.0, 1.0)
    img = (img * 255.0).round().astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(save_path, img)


def _write_summary(
    output_dir,
    pretrain,
    input_dir,
    device,
    model_name,
    status,
    num_discovered,
    num_succeeded,
    failures=None,
    warnings=None,
):
    summary = {
        "tool": "aunet",
        "checkpoint": str(pretrain),
        "input": str(input_dir),
        "output": str(output_dir),
        "device": str(device),
        "model_variant": model_name,
        "status": status,
        "num_discovered": int(num_discovered),
        "num_succeeded": int(num_succeeded),
        "num_failed": len(failures or []),
        "failures": failures or [],
        "warnings": warnings or [],
        "outputs": "clean prediction PNG files only; upstream Atom/Transmission/J auxiliary outputs are not exported by this wrapper.",
    }
    Path(output_dir, "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def run_inference(input_dir, output_dir, pretrain, model_name="thin_model", suffix="_dehazed", pad_multiple=16):
    os.makedirs(output_dir, exist_ok=True)

    image_paths = _collect_images(str(input_dir))
    if not image_paths:
        _write_summary(
            output_dir=output_dir,
            pretrain=pretrain,
            input_dir=input_dir,
            device="not_started",
            model_name=model_name,
            status="failed_before_inference",
            num_discovered=0,
            num_succeeded=0,
            warnings=[f"No supported images found in {input_dir}"],
        )
        raise FileNotFoundError(f"No supported images found in {input_dir}")

    if not os.path.exists(pretrain):
        raise FileNotFoundError(
            f"Checkpoint not found: {pretrain}. "
            "Extract the AU-Net thin checkpoint or pass --pretrain explicitly."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = _build_model(model_name).to(device)
    state_dict = _unwrap_checkpoint(torch.load(pretrain, map_location=device))
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    to_tensor = transforms.ToTensor()
    total = len(image_paths)
    failures = []
    succeeded = 0
    with torch.no_grad():
        for idx, path in enumerate(image_paths):
            name = os.path.basename(path)
            stem, _ = os.path.splitext(name)
            save_path = os.path.join(output_dir, f"{stem}{suffix}.png")
            print(f"[{idx + 1}/{total}] Processing: {name}")
            try:
                image = Image.open(path).convert("RGB")
                tensor = to_tensor(image).unsqueeze(0).to(device)
                tensor, orig_h, orig_w = _pad_to_multiple(tensor, pad_multiple)
                _, _, _, clean = model(tensor)
                clean = torch.clamp(clean[:, :, :orig_h, :orig_w], 0.0, 1.0)
                _save_tensor_as_image(clean, save_path)
                succeeded += 1
            except Exception as exc:
                raise SystemExit(f"Error processing {name}: {exc}") from exc

    status = "completed" if not failures else "completed_with_errors"
    if succeeded == 0:
        status = "failed"

    summary = _write_summary(
        output_dir=output_dir,
        pretrain=pretrain,
        input_dir=input_dir,
        device=device,
        model_name=model_name,
        status=status,
        num_discovered=total,
        num_succeeded=succeeded,
        failures=failures,
        warnings=[
            "Input is converted to RGB via PIL and reflect-padded to pad_multiple before inference; output is cropped back to the original size.",
            "Only the AU-Net clean output is exported; upstream auxiliary Atom/Transmission/J outputs are intentionally not exported.",
        ],
    )
    if succeeded == 0:
        raise RuntimeError(f"AU-Net inference failed for all {total} discovered image(s). See {output_dir}/run_summary.json")
    print(f"Done! Results saved to: {output_dir}")
    return summary


def main():
    args = parse_args()
    run_inference(
        input_dir=args.input,
        output_dir=args.output,
        pretrain=args.pretrain,
        model_name=args.model,
        suffix=args.suffix,
        pad_multiple=args.pad_multiple,
    )


if __name__ == "__main__":
    main()
