"""The agent loop of Algorithm 1.

Low resolution first: if the shorter side of the input is below 512 pixels, FunSR upscales it once
to 512 before the first perception (128 -> 512, factor 4). This step counts towards K.

Then every round:

1. perceive the current image with six binary questions; the active types are the detected types
   (cloud, haze, noise, blur, low light) that are neither closed nor repaired n times;
2. stop when no type is active, or when K steps have been taken;
3. run every tool in the pools of all active types on the current image (the merged candidate
   pool) and score every candidate against the current image;
4. execute the selected candidate (eorestore.scorer.select) and count one repair for its type, or
   abstain, keep the current image and close every active type of this round for good.

A type that perception stops reporting is simply not active in that round; it can come back later.
"""
from __future__ import annotations

import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from eorestore import tools
from eorestore.perception import Perception
from eorestore.scorer import Prediction, select
from eorestore.tools import LOOP_TYPES, Tool


class PerceiverLike(Protocol):
    def perceive(self, image: Path) -> Perception: ...


class ScorerLike(Protocol):
    def predict(self, step_input: Path, candidate: Path) -> Prediction: ...


class RunnerLike(Protocol):
    def run(self, tool: Tool, image: Path, out_dir: Path, *, scale: float | None = None) -> Path: ...


@dataclass
class LoopConfig:
    repair_cap: int = 3          # n: repairs per type before the type is dropped
    max_steps: int = 15          # K: steps in total, the low-resolution step included
    sr_target: int = 512         # images whose shorter side is below this are upscaled first
    tool_parallelism: int = 1    # tools run at the same time within one round


@dataclass
class LoopResult:
    status: str                  # "completed", or "stopped" when perception failed
    reason: str
    output: Path
    steps: list[dict[str, Any]] = field(default_factory=list)


def image_size(path: Path) -> tuple[int, int]:
    """(width, height), from the PNG header when possible."""
    with Path(path).open("rb") as fh:
        header = fh.read(24)
    if len(header) >= 24 and header.startswith(b"\x89PNG\r\n\x1a\n"):
        return int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")
    from PIL import Image

    with Image.open(path) as img:
        return img.size


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    with os.fdopen(fd, "w") as fh:
        json.dump(payload, fh, indent=1)
    os.replace(tmp, path)


def _run_tools(runner: RunnerLike, jobs: list[Tool], image: Path, step_dir: Path,
               parallelism: int) -> list[Path]:
    def one(tool: Tool) -> Path:
        return runner.run(tool, image, step_dir / "tools" / tool.name)

    if parallelism <= 1 or len(jobs) <= 1:
        return [one(t) for t in jobs]
    with ThreadPoolExecutor(max_workers=min(parallelism, len(jobs))) as pool:
        return list(pool.map(one, jobs))


def run(image: Path, work_dir: Path, *, perceiver: PerceiverLike, scorer: ScorerLike,
        runner: RunnerLike, config: LoopConfig | None = None) -> LoopResult:
    """Restore one image. Intermediate images and trajectory.json go to work_dir."""
    config = config or LoopConfig()
    image, work_dir = Path(image), Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    steps: list[dict[str, Any]] = []
    current = image
    repairs = {d: 0 for d in LOOP_TYPES}
    closed: set[str] = set()

    def finish(status: str, reason: str, extra: dict | None = None) -> LoopResult:
        _write_json(work_dir / "trajectory.json", {
            "input": str(image), "output": str(current), "status": status, "reason": reason,
            "config": asdict(config), "steps": steps, **(extra or {})})
        return LoopResult(status, reason, current, steps)

    # Low resolution: decided from the size, once, before the first perception.
    width, height = image_size(current)
    if min(width, height) < config.sr_target:
        scale = round(config.sr_target / min(width, height), 3)
        sr_tool = tools.BY_NAME["funsr"]
        out = runner.run(sr_tool, current, work_dir / "steps" / "step_00" / "tools" / sr_tool.name,
                         scale=scale)
        steps.append({"index": 0, "kind": "low_resolution", "input": str(current),
                      "scale": scale, "tool": sr_tool.name, "output": str(out)})
        current = Path(out)

    while True:
        if len(steps) >= config.max_steps:
            return finish("completed", "step_cap")

        perception = perceiver.perceive(current)
        if not perception.ok:
            return finish("stopped", "perception_failed",
                          {"failed_perception": {"input": str(current), **perception.to_record()}})
        detected = [d for d in LOOP_TYPES if d in perception.detected]
        capped = [d for d in LOOP_TYPES if d in detected and repairs[d] >= config.repair_cap]
        closed_seen = [d for d in LOOP_TYPES if d in detected and d in closed]
        active = [d for d in detected if repairs[d] < config.repair_cap and d not in closed]
        if not active:
            return finish("completed", "no_degradation" if not detected else "all_types_closed")

        index = len(steps)
        step_dir = work_dir / "steps" / f"step_{index:02d}"
        jobs = [t for d in active for t in tools.pool(d)]     # cloud first, as LOOP_TYPES
        outputs = dict(zip((t.name for t in jobs),
                           _run_tools(runner, jobs, current, step_dir, config.tool_parallelism)))
        predictions = [(t.name, scorer.predict(current, outputs[t.name])) for t in jobs]
        winner = select(predictions)
        winner_type = tools.BY_NAME[winner].type if winner else None
        closed_now = [] if winner else [d for d in LOOP_TYPES if d in active]
        steps.append({
            "index": index, "kind": "restore", "input": str(current),
            "perception": perception.to_record(), "detected": detected, "active": active,
            "repairs_before": dict(repairs), "capped_before": capped,
            "closed_before": closed_seen,
            "candidates": [{"tool": name, "paper_name": tools.BY_NAME[name].paper_name,
                            "type": tools.BY_NAME[name].type, "output": str(outputs[name]),
                            "prediction": pred.as_dict(), "eligible": pred.eligible}
                           for name, pred in predictions],
            "decision": "execute" if winner else "abstain",
            "winner": winner, "winner_type": winner_type, "closed_now": closed_now,
        })
        if winner is None:
            closed.update(active)
        else:
            repairs[winner_type] += 1
            current = Path(outputs[winner])
        _write_json(work_dir / "trajectory.json", {
            "input": str(image), "output": str(current), "status": "running", "reason": None,
            "config": asdict(config), "steps": steps})
