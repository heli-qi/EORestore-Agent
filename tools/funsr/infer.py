import os
import argparse
import glob
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM = Path(os.environ.get("EORESTORE_THIRD_PARTY", ROOT / "third_party")) / "FunSR"
WEIGHTS = Path(os.environ.get("EORESTORE_WEIGHTS", ROOT / "weights")) / "third_party" / "funsr"
if not UPSTREAM.is_dir():
    raise SystemExit(f"{UPSTREAM} not found; run scripts/setup_third_party.sh")
sys.path.insert(0, str(UPSTREAM))

import models
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'


class SimpleImageDataset(Dataset):
    """
    Args:
        file_paths: full paths of the images
        resize: optional (width, height) to resize the images to
    """
    def __init__(self, file_paths, resize=None):
        self.file_paths = file_paths
        self.resize = resize

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]

        img = Image.open(file_path).convert('RGB')
        if self.resize is not None:
            img = img.resize(self.resize, Image.BICUBIC)
        img = transforms.ToTensor()(img)

        filename = os.path.splitext(os.path.basename(file_path))[0]

        return {
            'img': img,
            'filename': filename
        }


def run_inference(loader, model, scale_ratio, save_path, data_norm):
    """
    Super-resolve every image of the loader and save the results.

    Args:
        loader: DataLoader of the input images
        model: FunSR
        scale_ratio: upscaling factor
        save_path: output folder
        data_norm: normalisation, {'img': {'sub': [0.5], 'div': [0.5]}}, applied as
                   normalized = (original - sub) / div
    """
    model.eval()

    # normalisation parameters
    t = data_norm['img']
    img_sub = torch.FloatTensor(t['sub']).view(1, -1, 1, 1).to(device)
    img_div = torch.FloatTensor(t['div']).view(1, -1, 1, 1).to(device)

    os.makedirs(save_path, exist_ok=True)

    pbar = tqdm(loader, leave=False, desc='inference')
    for batch in pbar:
        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(device)

        # normalise: [0,1] -> [-1,1]
        img = (batch['img'] - img_sub) / img_div

        # output size
        in_h, in_w = batch['img'].shape[-2:]
        out_h, out_w = int(in_h * scale_ratio), int(in_w * scale_ratio)

        # inference
        with torch.no_grad():
            preds = model(img, (out_h, out_w))

        if isinstance(preds, list):
            pred = preds[-1]
        else:
            pred = preds

        # denormalise: [-1,1] -> [0,1]
        pred = pred * img_div + img_sub

        # save the results
        file_names = batch.get('filename', None)
        if file_names is not None:
            for idx in range(len(batch['img'])):
                pred_img = pred[idx].cpu().numpy() * 255
                pred_img = np.clip(pred_img, a_min=0, a_max=255)
                pred_img = pred_img.astype(np.uint8)
                pred_img = pred_img.transpose(1, 2, 0)  # C H W -> H W C

                # BGR for cv2
                pred_img = cv2.cvtColor(pred_img, cv2.COLOR_RGB2BGR)

                out_file = f'{save_path}/{file_names[idx]}_{scale_ratio}x.png'
                cv2.imwrite(out_file, pred_img)

    print(f'Saved {len(loader.dataset)} images to {save_path}')


if __name__ == '__main__':
    # ==================== arguments ====================
    parser = argparse.ArgumentParser(description='FunSR super-resolution inference for EORestore-Agent')

    parser.add_argument('--input', type=str, required=True,
                        help='Input image folder')
    parser.add_argument('--output', type=str, default='infer_results',
                        help='Output folder for SR results')

    parser.add_argument('--model_path', type=str, default=str(WEIGHTS / 'AID_FunSR_RDN.pth'),
                        help='Path to pretrained model')
    parser.add_argument('--scale', type=float, default=4.0,
                        help='Super-resolution scale factor')

    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size (recommend 1 for arbitrary input sizes)')
    parser.add_argument('--resize', type=int, nargs=2, default=None,
                        help='Resize input images to (height, width), e.g., --resize 64 64')

    args = parser.parse_args()

    # FunSR's fixed normalisation
    DATA_NORM = {
        'img': {'sub': [0.5], 'div': [0.5]},
    }


    # ==================== data ====================
    # every image in the input folder and its subfolders
    img_extensions = ['*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff', '*.bmp']
    file_paths = []
    for ext in img_extensions:
        file_paths.extend(glob.glob(os.path.join(args.input, '**', ext), recursive=True))
        file_paths.extend(glob.glob(os.path.join(args.input, '**', ext.upper()), recursive=True))

    file_paths = sorted(set(file_paths))

    if len(file_paths) == 0:
        raise ValueError(f"No images found in {args.input}")

    print(f"Found {len(file_paths)} images in {args.input}")

    resize = tuple(args.resize) if args.resize else None

    dataset = SimpleImageDataset(file_paths, resize=resize)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=0,
                        pin_memory=True, shuffle=False, drop_last=False)

    # ==================== model ====================
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model not found: {args.model_path}")

    print(f"Loading model from {args.model_path}")
    model_spec = torch.load(args.model_path, map_location='cpu')['model']
    model = models.make(model_spec, load_sd=True).to(device)

    # ==================== inference ====================
    run_inference(loader, model, args.scale, args.output, DATA_NORM)
