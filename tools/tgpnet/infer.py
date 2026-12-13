"""TGPNet inference wrapper for EORestore-Agent.

Single image in, restored image out. The rest follows TGPNet's own test logic
(test/test_TGPNet.py + ImageCleanEPModel.test):

- TGPNet runs on 15 channels. For an RGB task the official IRBenchmarks_test tiles
  the RGB image 5 times (3 x 5 = 15). We replicate that here.
- The task is selected by a fixed 128x128 prompt map from data/type7.npy, indexed
  by task. The official model picks the row by substring-matching the file path. We
  instead map --task to the row index explicitly, which is deterministic and does not
  depend on the filename. The resulting prompt is identical to the official one.
- The network forward is model([lq_15ch, prompt]); the RGB result is the first 3
  output channels.

No GT is needed. Aligned with the standard tool-wrapper CLI (--input / --data_root /
--task / --output / --pretrain).
"""
import argparse
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM = Path(os.environ.get("EORESTORE_THIRD_PARTY", ROOT / "third_party")) / "TGPNet"
WEIGHTS = Path(os.environ.get("EORESTORE_WEIGHTS", ROOT / "weights")) / "third_party" / "tgpnet"
if not UPSTREAM.is_dir():
    raise SystemExit(f"{UPSTREAM} not found; run scripts/setup_third_party.sh")
sys.path.insert(0, str(UPSTREAM))

# task -> row index in data/type7.npy.
# Order taken from ImageCleanEPModel.test() in basicsr/models/image_restoration_model.py:
#   denois->0, decloud->1, deshadow->2, despeck->3, deblur->4, SEN12MS-CR->5
TASK_TO_PROMPT_IDX = {
    "denoise": 0,
    "decloud": 1,
    "deshadow": 2,
    "despeckle": 3,
    "deblur": 4,
}
VALID_TASKS = tuple(TASK_TO_PROMPT_IDX.keys())
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

DEFAULT_OPT = UPSTREAM / "option" / "TGPNet_test.yml"
DEFAULT_PRETRAIN = WEIGHTS / "TGPNet.pth"
PROMPT_NPY = UPSTREAM / "data" / "type7.npy"   # official task prompt maps, shape (7,128,128)
PAD_BASE = 16   # IRBenchmarks_test crops inputs to a multiple of 16 (crop_img base=16)


def build_parser(description="TGPNet inference wrapper for EORestore-Agent"):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input", type=str, default=None, help="Input image file or folder")
    parser.add_argument("--data_root", type=str, default=None, help="Benchmark root or its test split")
    parser.add_argument("--task", type=str, default=None, choices=VALID_TASKS,
                        help="Restoration task; selects the TGPNet task prompt (required)")
    parser.add_argument("--output", type=str, required=True, help="Output image folder")
    parser.add_argument("--pretrain", type=str, default=str(DEFAULT_PRETRAIN), help="Path to TGPNet checkpoint")
    parser.add_argument("--opt", type=str, default=str(DEFAULT_OPT), help="TGPNet option yml (network_g config)")
    return parser


def parse_args():
    parser = build_parser()
    args = parser.parse_args()
    _validate_args(args)
    return args


def _validate_args(args):
    provided = sum(v is not None for v in (args.input, args.data_root))
    if provided == 0:
        raise SystemExit("Provide one of --input or --data_root.")
    if provided > 1:
        raise SystemExit("Provide only one of --input or --data_root.")
    if args.task is None:
        raise SystemExit("--task is required for TGPNet (it selects the task prompt).")


def _collect_images(input_dir: Path):
    if input_dir.is_file():
        return [input_dir] if input_dir.suffix.lower() in IMG_EXTS else []
    return sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def _resolve_benchmark_dir(data_root: Path, task: str) -> Path:
    return data_root / "test" if (data_root / "test").is_dir() else data_root


def _load_tgpnet_class():
    # Load the TGPNet arch directly from its file. Importing via the basicsr package
    # (from basicsr.models.archs.TGP_Net import ...) triggers basicsr's registry
    # auto-import (models/__init__ + archs/__init__ scan and import every *_model.py
    # and *_Net.py), which drags in heavy and partly linux-only deps. TGP_Net.py is
    # self-contained (torch + einops), so we import it standalone.
    import importlib.util
    arch_file = UPSTREAM / "basicsr" / "models" / "archs" / "TGP_Net.py"
    spec = importlib.util.spec_from_file_location("tgpnet_arch", str(arch_file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.TGPNet


def _load_network(opt_path: str, pretrain: str, device: torch.device):
    TGPNet = _load_tgpnet_class()

    with open(opt_path, "r") as f:
        opt = yaml.safe_load(f)
    net_cfg = dict(opt["network_g"])
    net_cfg.pop("type", None)
    model = TGPNet(**net_cfg)

    state = torch.load(pretrain, map_location="cpu")
    if isinstance(state, dict):
        for key in ("params", "params_ema", "state_dict"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if isinstance(state, dict) and state and next(iter(state)).startswith("module."):
        state = OrderedDict((k[7:], v) for k, v in state.items())
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def _load_prompt(task: str, device: torch.device):
    arr = np.load(str(PROMPT_NPY)).astype(np.float32)   # (7, 128, 128)
    prompt = torch.from_numpy(arr[TASK_TO_PROMPT_IDX[task]])   # (128, 128)
    return prompt.unsqueeze(0).to(device)               # (1, 128, 128) batch dim


def _read_image_15ch(path: Path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0   # HxWx3, [0,1]
    rgb15 = np.concatenate([rgb] * 5, axis=2)                              # HxWx15 (tile x5)
    return torch.from_numpy(np.transpose(rgb15, (2, 0, 1))).unsqueeze(0)   # [1,15,H,W]


def _pad_to_multiple(tensor, base=PAD_BASE):
    _, _, h, w = tensor.shape
    ph = (base - h % base) % base
    pw = (base - w % base) % base
    if ph or pw:
        tensor = torch.nn.functional.pad(tensor, (0, pw, 0, ph), mode="reflect")
    return tensor, h, w


def _write_image(path: Path, tensor):
    img = tensor.squeeze(0).detach().cpu().clamp_(0, 1).permute(1, 2, 0).numpy()
    img = (img * 255.0).round().astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def run_inference(*, input_dir=None, output_dir, pretrain=None, opt=None,
                  task=None, tool_name="TGPNet"):
    if task not in TASK_TO_PROMPT_IDX:
        raise ValueError(f"Unknown TGPNet task: {task}. Choose from {VALID_TASKS}")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    input_dir = Path(input_dir).resolve()
    pretrain = str(pretrain or DEFAULT_PRETRAIN)
    opt = str(opt or DEFAULT_OPT)

    if not input_dir.exists():
        raise FileNotFoundError(f"Missing TGPNet input path: {input_dir}")
    for required in (pretrain, opt, str(PROMPT_NPY)):
        if not os.path.exists(required):
            raise FileNotFoundError(f"Required file not found: {required}")

    images = _collect_images(input_dir)
    if not images:
        raise FileNotFoundError(f"No images found in {input_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_network(opt, pretrain, device)
    prompt = _load_prompt(task, device)

    print(f"[{tool_name}] task={task} (prompt idx={TASK_TO_PROMPT_IDX[task]}) "
          f"input={input_dir} output={output_dir} device={device}")

    with torch.no_grad():
        total = len(images)
        for idx, path in enumerate(images, 1):
            print(f"[{idx}/{total}] {path.name}")
            lq = _read_image_15ch(path).to(device)
            lq, h, w = _pad_to_multiple(lq, PAD_BASE)
            out = model([lq, prompt])
            if isinstance(out, (list, tuple)):
                out = out[-1]
            out = out[:, 0:3, :h, :w].clamp_(0, 1)   # first 3 channels = RGB, unpad
            _write_image(output_dir / path.name, out)

    summary = {
        "tool": tool_name,
        "task": task,
        "prompt_index": TASK_TO_PROMPT_IDX[task],
        "prompt_npy": str(PROMPT_NPY),
        "checkpoint": pretrain,
        "opt": opt,
        "input": str(input_dir),
        "output": str(output_dir),
        "device": str(device),
        "num_processed": total,
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Done. Results saved to: {output_dir}")


def main():
    args = parse_args()
    input_dir = (Path(args.input).resolve() if args.input is not None
                 else _resolve_benchmark_dir(Path(args.data_root).resolve(), args.task))
    run_inference(
        input_dir=input_dir,
        output_dir=args.output,
        pretrain=args.pretrain,
        opt=args.opt,
        task=args.task,
        tool_name="TGPNet",
    )


if __name__ == "__main__":
    main()
