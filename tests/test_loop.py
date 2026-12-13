"""Behaviour of the agent loop with scripted perception, scores and tools (no GPU, no models)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from eorestore import perception
from eorestore.loop import LoopConfig, run
from eorestore.perception import DEFS, Perception
from eorestore.scorer import Prediction, select

GOOD = Prediction(1.0, 0.01, 0.01)
BAD = Prediction(-1.0, -0.01, -0.01)


def png(path: Path, value: int, size: int = 512) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((size, size, 3), value, np.uint8)).save(path)
    return path


class ScriptedPerceiver:
    """Returns the detected types of `rounds[i]` on the i-th call."""

    def __init__(self, rounds: list[list[str]]):
        self.rounds = list(rounds)
        self.seen: list[Path] = []

    def perceive(self, image: Path) -> Perception:
        self.seen.append(Path(image))
        detected = self.rounds.pop(0) if self.rounds else []
        return Perception(answers={d: ("A" if d in detected else "B") for d in DEFS})


class ScriptedScorer:
    def __init__(self, preds: dict[str, Prediction], default: Prediction = BAD):
        self.preds, self.default = preds, default
        self.calls: list[tuple[str, str]] = []

    def predict(self, step_input: Path, candidate: Path) -> Prediction:
        self.calls.append((str(step_input), str(candidate)))
        tool = Path(candidate).parent.name
        return self.preds.get(tool, self.default)


class FakeRunner:
    def __init__(self, size: int = 512, value: int = 200):
        self.size, self.value = size, value
        self.calls: list[tuple[str, float | None]] = []

    def run(self, tool, image, out_dir, *, scale=None):
        self.calls.append((tool.name, scale))
        size = int(512) if tool.type == "sr" else Image.open(image).size[0]
        return png(Path(out_dir) / Path(image).name, self.value, size)


def test_questions_follow_s1():
    text = "\n\n".join(perception.question(d) for d in DEFS)
    assert list(DEFS) == ["cloud", "haze", "noise", "blur", "dark", "sr"]
    assert hashlib.sha256(text.encode()).hexdigest() == (
        "485ba81d0e06d9a4ab39bbfc0bbb2f7fd8af9fd5b904111df5876a164715238f")


def test_type_slot_holds_the_paper_names():
    q = perception.question("dark")
    assert 'degradation "low light" present' in q and 'Definition of "low light": low light /' in q
    assert 'degradation "low resolution" present' in perception.question("sr")
    assert q.endswith("Answer with the single letter A or B, and your reasoning for making the decision.")


@pytest.mark.parametrize("text,answer", [
    ("A", "A"), ("B", "B"),
    ("A) Yes, it is clearly present. Thin haze lowers the contrast everywhere.", "A"),
    ("B. The scene is sharp and well exposed.", "B"),
    ("**A**\n\nReasoning: white cloud bodies cover the upper left.", "A"),
    ("(B) No, it is not present", "B"),
    ("Answer: B\nThe image is bright.", "B"),
    ("<think>A?</think>B", "B"),
    ("Based on the image, the answer is A.", None),
    ("The answer is B.", None),
    ("maybe", None), ("", None),
])
def test_the_answer_is_the_letter_that_opens_the_reply(text, answer):
    assert perception.parse_binary_answer(text) == answer


def test_select_pareto_then_largest_psnr():
    preds = [("a", Prediction(3.0, -0.01, 0.1)),   # best PSNR but SSIM drops: not eligible
             ("b", Prediction(1.0, 0.0, 0.0)),
             ("c", Prediction(2.0, 0.1, 0.0))]
    assert select(preds) == "c"


def test_select_abstains_without_strict_gain():
    assert select([("a", Prediction(0.0, 0.2, 0.2))]) is None
    assert select([("a", BAD)]) is None


def test_select_keeps_pool_order_on_ties():
    assert select([("a", Prediction(1.0, 0, 0)), ("b", Prediction(1.0, 0, 0))]) == "a"


def test_low_resolution_runs_funsr_once_before_perception(tmp_path):
    img = png(tmp_path / "in" / "x.png", 50, size=128)
    perceiver = ScriptedPerceiver([[]])
    runner = FakeRunner()
    res = run(img, tmp_path / "w", perceiver=perceiver, scorer=ScriptedScorer({}), runner=runner)
    assert runner.calls == [("funsr", 4.0)]
    assert res.steps[0]["kind"] == "low_resolution" and res.steps[0]["scale"] == 4.0
    assert perceiver.seen == [Path(res.steps[0]["output"])]
    assert (res.status, res.reason) == ("completed", "no_degradation")


def test_merged_pool_and_execution(tmp_path):
    img = png(tmp_path / "in" / "x.png", 50)
    scorer = ScriptedScorer({"restormer_denoise": GOOD})
    res = run(img, tmp_path / "w", perceiver=ScriptedPerceiver([["haze", "noise"], []]),
              scorer=scorer, runner=FakeRunner())
    step = res.steps[0]
    assert [c["tool"] for c in step["candidates"]] == [
        "dehazeformer", "psmbnet", "rsdformer", "aunet", "ada4dir_dehaze", "restormer_dehaze",
        "ada4dir_denoise", "restormer_denoise"]
    assert (step["decision"], step["winner"], step["winner_type"]) == ("execute", "restormer_denoise", "noise")
    assert res.output == Path(step["candidates"][-1]["output"])
    assert res.reason == "no_degradation"
    saved = json.loads((tmp_path / "w" / "trajectory.json").read_text())
    assert saved["status"] == "completed" and len(saved["steps"]) == 1


def test_abstention_closes_every_active_type(tmp_path):
    img = png(tmp_path / "in" / "x.png", 50)
    res = run(img, tmp_path / "w", perceiver=ScriptedPerceiver([["haze", "blur"], ["blur"]]),
              scorer=ScriptedScorer({}), runner=FakeRunner())
    assert res.steps[0]["decision"] == "abstain"
    assert res.steps[0]["closed_now"] == ["haze", "blur"]
    assert res.output == img
    assert res.reason == "all_types_closed"


def test_repair_cap(tmp_path):
    img = png(tmp_path / "in" / "x.png", 50)
    res = run(img, tmp_path / "w", perceiver=ScriptedPerceiver([["dark"]] * 5),
              scorer=ScriptedScorer({"ada4dir_lowlight": GOOD}), runner=FakeRunner(),
              config=LoopConfig(repair_cap=3))
    assert [s["winner"] for s in res.steps] == ["ada4dir_lowlight"] * 3
    assert res.reason == "all_types_closed"


def test_step_cap_counts_the_low_resolution_step(tmp_path):
    img = png(tmp_path / "in" / "x.png", 50, size=128)
    res = run(img, tmp_path / "w", perceiver=ScriptedPerceiver([["noise"], ["blur"], ["dark"]]),
              scorer=ScriptedScorer({}, default=GOOD), runner=FakeRunner(),
              config=LoopConfig(max_steps=3))
    assert len(res.steps) == 3 and res.reason == "step_cap"


def test_perception_failure_stops(tmp_path):
    class Broken:
        def perceive(self, image):
            return Perception(answers={d: None for d in DEFS}, error="no A/B answer")

    img = png(tmp_path / "in" / "x.png", 50)
    res = run(img, tmp_path / "w", perceiver=Broken(), scorer=ScriptedScorer({}), runner=FakeRunner())
    assert (res.status, res.reason, res.output) == ("stopped", "perception_failed", img)
