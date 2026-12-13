"""The 17 restoration tools of Table 1 and the candidate pool of each degradation type.

`name` is the internal name used in trajectories, `paper_name` the name in Table 1. Each tool runs
in its own conda environment through its wrapper script under tools/, which reads the upstream
code from third_party/ and the weights from weights/ (see the README).
"""
from __future__ import annotations

from dataclasses import dataclass

# Types in the order the loop records them. Low resolution (sr) is handled before the loop.
LOOP_TYPES = ("cloud", "haze", "noise", "blur", "dark")
TYPE_NAMES = {"cloud": "Cloud", "haze": "Haze", "noise": "Noise", "blur": "Blur",
              "dark": "Low light", "sr": "Low resolution"}

ENV_AGENT = "eorestore"
ENV_CLOUD = "eorestore-cloud"
ENV_HAZE = "eorestore-haze"
ENV_ADA4DIR = "eorestore-ada4dir"
ENV_SR = "eorestore-sr"


@dataclass(frozen=True)
class Tool:
    name: str
    paper_name: str
    type: str
    env: str
    script: str                      # wrapper, relative to the repository root
    args: tuple[str, ...] = ()       # fixed extra arguments of the wrapper


TOOLS: tuple[Tool, ...] = (
    Tool("spagan", "SpA-GAN", "cloud", ENV_CLOUD, "tools/spagan/infer.py"),
    Tool("acacrnet", "ACA-CRNet", "cloud", ENV_CLOUD, "tools/acacrnet/infer.py"),
    Tool("ddpmenhance", "MSDA-CR", "cloud", ENV_CLOUD, "tools/msdacr/infer.py"),
    Tool("tgpnet", "TGPNet", "cloud", ENV_CLOUD, "tools/tgpnet/infer.py", ("--task", "decloud")),
    Tool("dehazeformer", "DehazeFormer", "haze", ENV_HAZE, "tools/dehazeformer/infer.py"),
    Tool("psmbnet", "PSMB-Net", "haze", ENV_HAZE, "tools/psmbnet/infer.py"),
    Tool("rsdformer", "RSDformer", "haze", ENV_HAZE, "tools/rsdformer/infer.py"),
    Tool("aunet", "AU-Net", "haze", ENV_HAZE, "tools/aunet/infer.py"),
    Tool("ada4dir_dehaze", "Ada4DIR_h", "haze", ENV_ADA4DIR, "tools/ada4dir/infer.py", ("--task", "haze")),
    Tool("restormer_dehaze", "Restormer_h", "haze", ENV_AGENT, "tools/restormer/infer.py", ("--task", "haze")),
    Tool("ada4dir_denoise", "Ada4DIR_n", "noise", ENV_ADA4DIR, "tools/ada4dir/infer.py", ("--task", "noise")),
    Tool("restormer_denoise", "Restormer_n", "noise", ENV_AGENT, "tools/restormer/infer.py", ("--task", "noise")),
    Tool("ada4dir_deblur", "Ada4DIR_b", "blur", ENV_ADA4DIR, "tools/ada4dir/infer.py", ("--task", "blur")),
    Tool("restormer_deblur", "Restormer_b", "blur", ENV_AGENT, "tools/restormer/infer.py", ("--task", "blur")),
    Tool("ada4dir_lowlight", "Ada4DIR_l", "dark", ENV_ADA4DIR, "tools/ada4dir/infer.py", ("--task", "dark")),
    Tool("restormer_lowlight", "Restormer_l", "dark", ENV_AGENT, "tools/restormer/infer.py", ("--task", "dark")),
    Tool("funsr", "FunSR", "sr", ENV_SR, "tools/funsr/infer.py"),
)

BY_NAME = {t.name: t for t in TOOLS}


def pool(degradation: str) -> list[Tool]:
    """The candidate pool of one type, in the fixed order of TOOLS."""
    tools = [t for t in TOOLS if t.type == degradation]
    if not tools:
        raise KeyError(f"no tools for degradation type {degradation!r}")
    return tools
