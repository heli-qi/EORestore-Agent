#!/usr/bin/env python3
"""Evaluate restored real Sentinel-2 pairs the way Table 7 of the paper does.

    python scripts/eval_real.py OUTPUTS --pairs DATA/real_pairs [--csv per_pair.csv]

OUTPUTS is a folder with one restored image per pair, <pair_id>.png; scripts/run_agent.py writes
them to OUT/final/. --pairs is the real_pairs folder of the dataset. To score the degraded inputs
themselves (the Input row of Table 7), pass DATA/real_pairs/input as OUTPUTS.

Every pair is scored on the full image against its reference: PSNR, SSIM and LPIPS. A cloud pair
also gets PSNRc, the PSNR inside cloud_mask/<pair_id>.png, when the mask holds at least 2,621 pixels
(1% of the 512 x 512 tile; 62 of the 67 cloud pairs reach it). A haze pair also gets DC, the mean
dark channel (15 x 15) of the output. The summary is the mean of each metric over the pairs of each
group. LPIPS runs on the CPU unless --device says otherwise.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eorestore import metrics  # noqa: E402

MIN_MASK_PX = 2621
GROUPS = ("cloud", "haze")


def read_pairs(pairs_dir: Path) -> list[dict]:
    with open(pairs_dir / "pairs.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{pairs_dir / 'pairs.csv'} lists no pairs")
    unknown = sorted({r["group"] for r in rows} - set(GROUPS))
    if unknown:
        raise SystemExit(f"unknown groups in pairs.csv: {unknown}")
    return rows


def read_mask(path: Path) -> np.ndarray:
    m = np.asarray(Image.open(path).convert("L"))
    values = set(np.unique(m).tolist())
    if not values <= {0, 255}:
        raise SystemExit(f"{path}: a cloud mask holds only 0 and 255, found {sorted(values)[:5]}")
    return m == 255


def score(pairs: list[dict], outputs: Path, pairs_dir: Path, device: str) -> list[dict]:
    missing = [p["pair_id"] for p in pairs if not (outputs / f"{p['pair_id']}.png").is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(pairs)} pairs have no image in {outputs}, "
                         f"e.g. {missing[:3]}")
    lpips = metrics.Lpips(device=device)
    rows = []
    for k, p in enumerate(pairs, 1):
        pid = p["pair_id"]
        img = outputs / f"{pid}.png"
        ref = pairs_dir / "reference" / f"{pid}.png"
        r = {"pair_id": pid, "group": p["group"],
             "psnr": metrics.psnr(img, ref), "ssim": metrics.ssim(img, ref), "lpips": lpips(img, ref),
             "cloud_mask_px": "", "psnr_c": "", "dark_channel": ""}
        if p["group"] == "cloud":
            mask = read_mask(pairs_dir / "cloud_mask" / f"{pid}.png")
            r["cloud_mask_px"] = int(mask.sum())
            if mask.sum() >= MIN_MASK_PX:
                r["psnr_c"] = metrics.masked_psnr(img, ref, mask)
        else:
            r["dark_channel"] = metrics.dark_channel_mean(img)
        rows.append(r)
        if k % 20 == 0 or k == len(pairs):
            print(f"  scored {k}/{len(pairs)}", flush=True)
    return rows


def mean(values) -> float | None:
    v = [x for x in values if x != ""]
    return statistics.mean(v) if v else None


def summary(rows: list[dict]) -> list[dict]:
    out = []
    for group in GROUPS:
        g = [r for r in rows if r["group"] == group]
        rec = {"group": group, "n": len(g),
               **{m: mean(r[m] for r in g) for m in ("psnr", "ssim", "lpips")}}
        if group == "cloud":
            rec["psnr_c"] = mean(r["psnr_c"] for r in g)
            rec["n_psnr_c"] = sum(r["psnr_c"] != "" for r in g)
        else:
            rec["dark_channel"] = mean(r["dark_channel"] for r in g)
        out.append(rec)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("outputs", type=Path, help="folder of <pair_id>.png")
    ap.add_argument("--pairs", type=Path, required=True, help="the dataset's real_pairs folder")
    ap.add_argument("--device", default="cpu", help="device of LPIPS")
    ap.add_argument("--csv", type=Path, help="write the per-pair scores here")
    a = ap.parse_args()

    pairs = read_pairs(a.pairs)
    rows = score(pairs, a.outputs, a.pairs, a.device)
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {a.csv}")
    for rec in summary(rows):
        line = (f"{rec['group']:5s} n={rec['n']:3d}  PSNR {rec['psnr']:.2f}  SSIM {rec['ssim']:.3f}  "
                f"LPIPS {rec['lpips']:.3f}")
        if rec["group"] == "cloud":
            line += f"  PSNRc {rec['psnr_c']:.2f} (n={rec['n_psnr_c']})"
        else:
            line += f"  DC {rec['dark_channel']:.3f}"
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
