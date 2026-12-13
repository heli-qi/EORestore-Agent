"""Restore images with EORestore-Agent.

    python scripts/run_agent.py INPUT [INPUT ...] --out OUT

INPUT is a PNG file or a folder of PNG files. For every image the trajectory and the intermediate
images go to OUT/runs/<name>/ and the restored image to OUT/final/<name>.png. The perception VLM
must already be served (scripts/serve_perception.sh); the tools run in their conda environments.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eorestore import paths  # noqa: E402
from eorestore.loop import LoopConfig, run  # noqa: E402
from eorestore.perception import Perceiver  # noqa: E402
from eorestore.runner import CondaToolRunner  # noqa: E402
from eorestore.scorer import Scorer  # noqa: E402


def images(inputs: list[Path]) -> list[Path]:
    found: list[Path] = []
    for p in inputs:
        if p.is_dir():
            found += sorted(q for q in p.iterdir() if q.suffix.lower() == ".png")
        elif p.is_file():
            found.append(p)
        else:
            raise SystemExit(f"input not found: {p}")
    names = [p.stem for p in found]
    if len(set(names)) != len(names):
        raise SystemExit("input images must have distinct file names")
    if not found:
        raise SystemExit("no PNG images in the inputs")
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vlm-url", default="http://127.0.0.1:30000/v1",
                    help="OpenAI-compatible URL of the perception server")
    ap.add_argument("--vlm-model", default="eorestore-perception",
                    help="served model name of the perception VLM")
    ap.add_argument("--vlm-api-key", default=os.environ.get("EORESTORE_VLM_API_KEY", "EMPTY"))
    ap.add_argument("--device", default="cuda", help="device of the scorer (DINOv3 and members)")
    ap.add_argument("--repair-cap", type=int, default=3, help="n in the paper")
    ap.add_argument("--max-steps", type=int, default=15, help="K in the paper")
    ap.add_argument("--tool-parallelism", type=int, default=1,
                    help="tools run at the same time within a round (mind the GPU memory)")
    ap.add_argument("--conda", default="conda", help="conda executable used to run the tools")
    args = ap.parse_args()

    todo = images(args.inputs)
    perceiver = Perceiver(base_url=args.vlm_url, model=args.vlm_model, api_key=args.vlm_api_key)
    scorer = Scorer(paths.SCORER_MEMBERS, device=args.device,
                    dinov3_repo=paths.DINOV3_REPO, dinov3_weights=paths.DINOV3_WEIGHTS)
    runner = CondaToolRunner(paths.REPO_ROOT, conda=args.conda)
    config = LoopConfig(repair_cap=args.repair_cap, max_steps=args.max_steps,
                        tool_parallelism=args.tool_parallelism)

    stopped = 0
    for img in todo:
        result = run(img, args.out / "runs" / img.stem, perceiver=perceiver, scorer=scorer,
                     runner=runner, config=config)
        final = args.out / "final" / f"{img.stem}.png"
        final.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(result.output, final)
        changed = sum(1 for s in result.steps
                      if s["kind"] == "low_resolution" or s["decision"] == "execute")
        print(f"{img.name}: {result.status} ({result.reason}), {len(result.steps)} steps, "
              f"{changed} changed the image -> {final}")
        if result.status != "completed":
            stopped += 1
            print(f"  WARNING: {img.name} stopped early; see {args.out / 'runs' / img.stem / 'trajectory.json'}")
    print(f"done: {len(todo)} images, {stopped} stopped early")
    return 1 if stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
