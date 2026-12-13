#!/usr/bin/env python3
"""Evaluate restored tiles of the synthetic benchmark the way Table 2 of the paper does.

    python scripts/eval_synthetic.py RESULTS --benchmark DATA/synthetic_benchmark --mdrs-root MDRS
        [--tiles scripts/subset27_tiles.txt] [--chains cloud,blur_dark] [--csv per_tile.csv]

RESULTS holds one folder per chain, RESULTS/<chain>/final/<tile>.png, which is what
`python scripts/run_agent.py DATA/synthetic_benchmark/images/<chain> --out RESULTS/<chain>` writes.
--benchmark is the synthetic_benchmark folder of the dataset; its mapping.csv gives every tile's
chain, N and clean reference. --mdrs-root is the folder of the MDRS-Landsat test archive that holds
test/clean/; the clean references are not part of our dataset. With --inputs the degraded inputs
of the benchmark are scored instead of RESULTS (the Degraded input row).

Each tile: an image whose size differs from its clean reference is first resized to the reference
size (PIL bicubic), then PSNR, SSIM and LPIPS are computed against the reference. Each chain gets
the mean over its tiles, each N the mean over its chains (Table 2), and All the mean over all
chains. All 270 tiles of a chain are used unless --tiles names a subset; the decision-loop ablation
of Section 4.3 uses scripts/subset27_tiles.txt.
"""
from __future__ import annotations

import argparse
import collections
import csv
import statistics
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eorestore import metrics  # noqa: E402

METRICS = ("psnr", "ssim", "lpips")


def read_mapping(benchmark: Path) -> list[dict]:
    with open(benchmark / "mapping.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{benchmark / 'mapping.csv'} lists no tiles")
    return rows


def read_tiles(path: Path) -> dict[str, set[str]]:
    wanted: dict[str, set[str]] = collections.defaultdict(set)
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        chain, tile = line.split()
        wanted[chain].add(tile)
    return wanted


def select(rows: list[dict], chains: list[str] | None, tiles: dict[str, set[str]] | None) -> list[dict]:
    known = {r["chain"] for r in rows}
    unknown = sorted(set(chains or []) - known) + sorted(set(tiles or {}) - known)
    if unknown:
        raise SystemExit(f"unknown chains: {unknown}")
    scope = list(chains) if chains else (sorted(tiles) if tiles is not None else sorted(known))
    if tiles is not None:
        for c in scope:
            have = {r["mdrs_landsat_test_tile"] for r in rows if r["chain"] == c}
            want = tiles.get(c, set())
            if not want:
                raise SystemExit(f"--tiles names no tile of chain {c}")
            if not want <= have:
                raise SystemExit(f"--tiles names tiles that chain {c} does not hold: {sorted(want - have)[:5]}")
    picked = [r for r in rows if r["chain"] in scope
              and (tiles is None or r["mdrs_landsat_test_tile"] in tiles[r["chain"]])]
    if not picked:
        raise SystemExit("no tile selected")
    return picked


def score(rows: list[dict], image_of, mdrs_root: Path, device: str) -> list[dict]:
    missing = [image_of(r) for r in rows if not image_of(r).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(rows)} images are missing, e.g. {missing[:3]}")
    refs = [mdrs_root / r["mdrs_landsat_clean_file"] for r in rows]
    absent = [p for p in refs if not p.is_file()]
    if absent:
        raise SystemExit(f"{len(absent)} clean references are missing under {mdrs_root}, e.g. {absent[:3]}")
    lpips = metrics.Lpips(device=device)
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for k, (r, ref) in enumerate(zip(rows, refs), 1):
            img = metrics.resize_like_reference(image_of(r), ref, Path(tmp))
            out.append({"chain": r["chain"], "N": int(r["N"]), "tile": r["mdrs_landsat_test_tile"],
                        "psnr": metrics.psnr(img, ref), "ssim": metrics.ssim(img, ref),
                        "lpips": lpips(img, ref)})
            if k % 500 == 0 or k == len(rows):
                print(f"  scored {k}/{len(rows)}", flush=True)
    return out


def summarize(scores: list[dict]) -> tuple[dict, dict, dict]:
    per_chain: dict[str, dict] = {}
    for chain in dict.fromkeys(s["chain"] for s in scores):
        rows = [s for s in scores if s["chain"] == chain]
        per_chain[chain] = {"N": rows[0]["N"], "n": len(rows),
                            **{m: statistics.mean(s[m] for s in rows) for m in METRICS}}
    per_n = {}
    for n in sorted({c["N"] for c in per_chain.values()}):
        cs = [c for c in per_chain.values() if c["N"] == n]
        per_n[n] = {"chains": len(cs), **{m: statistics.mean(c[m] for c in cs) for m in METRICS}}
    overall = {"chains": len(per_chain),
               **{m: statistics.mean(c[m] for c in per_chain.values()) for m in METRICS}}
    return per_chain, per_n, overall


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results", type=Path, nargs="?", help="RESULTS/<chain>/final/<tile>.png")
    ap.add_argument("--benchmark", type=Path, required=True, help="the dataset's synthetic_benchmark folder")
    ap.add_argument("--mdrs-root", type=Path, required=True, help="folder holding test/clean/ of MDRS-Landsat")
    ap.add_argument("--inputs", action="store_true", help="score the degraded inputs instead of RESULTS")
    ap.add_argument("--tiles", type=Path, help="evaluate only these '<chain> <tile>' lines")
    ap.add_argument("--chains", help="comma-separated chains (default: every chain)")
    ap.add_argument("--device", default="cuda", help="device of LPIPS")
    ap.add_argument("--csv", type=Path, help="write the per-tile scores here")
    a = ap.parse_args()
    if a.inputs == (a.results is not None):
        raise SystemExit("give either RESULTS or --inputs")

    rows = select(read_mapping(a.benchmark), a.chains.split(",") if a.chains else None,
                  read_tiles(a.tiles) if a.tiles else None)
    def image_of(r: dict) -> Path:
        if a.inputs:
            return a.benchmark / r["file"]
        return a.results / r["chain"] / "final" / f"{r['mdrs_landsat_test_tile']}.png"

    scores = score(rows, image_of, a.mdrs_root, a.device)
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(scores[0]))
            w.writeheader()
            w.writerows(scores)
        print(f"wrote {a.csv}")

    per_chain, per_n, overall = summarize(scores)
    for chain, c in per_chain.items():
        print(f"  N={c['N']} {chain:32s} n={c['n']:3d}  {c['psnr']:6.2f} {c['ssim']:.3f} {c['lpips']:.3f}")
    for n, v in per_n.items():
        print(f"N={n} ({v['chains']} chains)  PSNR {v['psnr']:.2f}  SSIM {v['ssim']:.3f}  LPIPS {v['lpips']:.3f}")
    print(f"All ({overall['chains']} chains)  PSNR {overall['psnr']:.2f}  SSIM {overall['ssim']:.3f}  "
          f"LPIPS {overall['lpips']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
