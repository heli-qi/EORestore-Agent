"""Perception: one binary question per degradation type, asked of the fine-tuned VLM.

Every round asks six questions about the current image, one per type. The prompt template and the
definitions are those of Section S1 of the paper's supplementary material, word for word, and the
{type} slot holds the paper's type name (cloud, haze, noise, blur, low light, low resolution). The
model is served by sglang behind an OpenAI-compatible endpoint and queried with temperature 0 and
thinking disabled. The template asks for the letter and the reasoning behind it, so the answer is
the A or B at the start of the reply.

The answer about low resolution is recorded but does not enter the loop: low resolution is decided
from the image size before the first round (see eorestore.loop).
"""
from __future__ import annotations

import base64
import mimetypes
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

# Internal type name -> definition (S1.2), in the paper's order.
DEFS = {
    "cloud": ("visible cloud contamination: the image contains distinct white or gray cloud bodies, wisps, "
              "patches, streaks, or opaque/translucent regions with spatial structure. Clouds may partially "
              "or fully obscure the ground and may be accompanied by darker cloud shadows. Structured thin "
              "cirrus, cloud wisps, cloud streaks, or cloud patches should be classified as cloud, not haze. "
              "Do not classify bright terrain surfaces, rooftops, snow, sand, salt flats, sunglint, or other "
              "terrain-aligned bright objects as cloud if they do not visibly obscure the ground."),
    "haze": ("broad atmospheric veil: the image is affected by a smooth, widespread atmospheric veil that "
             "reduces contrast and visibility. Colors may look washed out, desaturated, pale, or slightly "
             "bluish/gray, while the ground scene remains partly visible. The dominant cue is a broad "
             "low-contrast veil, not distinct cloud bodies, cloud patches, cloud wisps, or cloud shadows."),
    "noise": ("irregular sensor or acquisition noise: the image contains unnatural fine-scale fluctuations, "
              "grain, speckle, or color/intensity variations that are not aligned with real terrain, "
              "vegetation, buildings, roads, clouds, or other scene structures. The dominant cue is "
              "irregular visual contamination over the image, not natural land-cover texture, urban detail, "
              "compression blocks, tiling seams, or resampling artifacts."),
    "blur": ("loss of sharpness: the image has reduced sharpness because edges, boundaries, and textures "
             "appear smoothly softened, smeared, or fuzzy. Objects are still present at the expected spatial "
             "scale, but their contours and fine textures are less crisp. The dominant cue is softened "
             "image detail and fuzzy boundaries, not insufficient spatial sampling, haze, noise, or darkness."),
    "dark": ("low light / underexposed appearance: for normal daytime optical remote sensing "
             "imagery, the image is globally too dark, with low brightness across large areas, compressed "
             "shadow regions, and reduced visibility due to insufficient illumination or poor exposure. "
             "Local terrain shadows or cloud shadows alone do NOT count as global dark degradation."),
    "sr": ("low spatial resolution / insufficient spatial sampling: the scene appears under-resolved, with "
           "too little spatial detail for the expected remote sensing observation. Fine structures such as "
           "small buildings, narrow roads, field boundaries, object edges, and high-frequency textures are "
           "not clearly resolvable; they may appear missing, merged, jagged, blocky, or overly simplified. "
           "The dominant cue is insufficient spatial sampling or pixel-level coarseness, not smooth image "
           "blur, haze, noise, or darkness."),
}

# Internal type name -> the paper's type name, which fills {type}.
PROMPT_NAMES = {"cloud": "cloud", "haze": "haze", "noise": "noise", "blur": "blur",
                "dark": "low light", "sr": "low resolution"}

QUESTION_TEMPLATE = (  # S1.1
    "You are an expert remote sensing image quality analyst. Examine the image.\n"
    'Question: Is the degradation "{type}" present in this image?\n'
    'Definition of "{type}": {definition}\n'
    "A) Yes, it is clearly present\n"
    "B) No, it is not present\n"
    "Answer with the single letter A or B, and your reasoning for making the decision."
)


def question(degradation: str) -> str:
    return QUESTION_TEMPLATE.format(type=PROMPT_NAMES[degradation], definition=DEFS[degradation])


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)


# The letter that opens the reply, after whitespace, markdown emphasis, an opening bracket and an
# optional "Answer:". It must not be the first letter of a word ("Based ..." is not B).
_ANSWER_AT_START = re.compile(r"^[\s*_(\[]*(?:(?i:answer)\s*[:\uff1a]?[\s*_(\[]*)?([AB])(?![A-Za-z0-9])")


def parse_binary_answer(text: str) -> str | None:
    match = _ANSWER_AT_START.match(_strip_think(text or ""))
    return match.group(1) if match else None


def _encode_image(path: Path) -> tuple[str, str]:
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return data, mime


def _message_fields(resp: Any) -> tuple[str, str]:
    """(content, reasoning_content) of the first choice of an OpenAI-compatible response."""
    message = resp.choices[0].message
    content = message.content or ""
    reasoning = (getattr(message, "reasoning_content", None)
                 or getattr(message, "reasoning", None) or "")
    extra = getattr(message, "model_extra", None)
    if not reasoning and isinstance(extra, dict):
        reasoning = extra.get("reasoning_content") or extra.get("reasoning") or ""
    return str(content), str(reasoning)


@dataclass
class Call:
    degradation: str
    content: str
    reasoning_content: str
    answer: str | None
    elapsed_seconds: float
    error: str | None = None


@dataclass
class Perception:
    answers: dict[str, str | None]
    calls: list[Call] = field(default_factory=list)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def detected(self) -> list[str]:
        """Types answered A, in DEFS order."""
        return [d for d, a in self.answers.items() if a == "A"]

    def to_record(self) -> dict[str, Any]:
        return {
            "answers": dict(self.answers),
            "error": self.error,
            "calls": [vars(c) for c in self.calls],
        }


class Perceiver:
    """Asks the six questions of DEFS about one image through an OpenAI-compatible endpoint."""

    def __init__(self, *, base_url: str | None = None, model: str, api_key: str = "EMPTY",
                 max_tokens: int = 32768, temperature: float = 0.0,
                 completion_create: Callable[..., Any] | None = None) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        if completion_create is None:
            if not base_url:
                raise ValueError("base_url is required (the URL of the sglang server, e.g. "
                                 "http://127.0.0.1:30000/v1)")
            from openai import OpenAI

            completion_create = OpenAI(base_url=base_url, api_key=api_key).chat.completions.create
        self._create = completion_create

    def _ask(self, image: Path, degradation: str) -> Call:
        b64, mime = _encode_image(image)
        started = time.monotonic()
        try:
            resp = self._create(
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question(degradation)},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    ],
                }],
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            content, reasoning = _message_fields(resp)
        except Exception as exc:  # recorded on the call and reported as a perception failure
            return Call(degradation, "", "", None, time.monotonic() - started,
                        error=f"{type(exc).__name__}: {exc}")
        answer = parse_binary_answer(content)
        if answer is None:
            answer = parse_binary_answer(reasoning)
        return Call(degradation, content, reasoning, answer, time.monotonic() - started)

    def perceive(self, image: Path) -> Perception:
        calls = [self._ask(Path(image), d) for d in DEFS]
        answers = {c.degradation: c.answer for c in calls}
        bad = [c for c in calls if c.answer not in ("A", "B")]
        error = None
        if bad:
            error = "no A/B answer for " + ", ".join(
                f"{c.degradation} ({c.error or repr(c.content[:80])})" for c in bad)
        return Perception(answers=answers, calls=calls, error=error)
