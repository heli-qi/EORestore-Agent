"""Runs one tool on one image, in the tool's own conda environment."""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

from eorestore.tools import Tool

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


class ToolError(RuntimeError):
    pass


def _images(folder: Path) -> dict[Path, float]:
    if not folder.is_dir():
        return {}
    return {p: p.stat().st_mtime for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}


class CondaToolRunner:
    """`conda run -n <env> python <wrapper> --input <dir> --output <dir> [args]`.

    The wrappers take a folder, so the image is linked into a temporary folder of its own. The
    wrapper must write exactly one image into the output folder; anything else is an error.
    """

    def __init__(self, repo_root: Path, conda: str = "conda") -> None:
        self.repo_root = Path(repo_root).resolve()
        self.conda = conda

    def command(self, tool: Tool, input_dir: Path, out_dir: Path,
                scale: float | None = None) -> list[str]:
        cmd = [self.conda, "run", "-n", tool.env, "python", str(self.repo_root / tool.script),
               "--input", str(input_dir), "--output", str(out_dir), *tool.args]
        if tool.type == "sr":
            if scale is None:
                raise ValueError(f"{tool.name} needs the upscaling factor")
            cmd += ["--scale", str(scale)]
        return cmd

    def run(self, tool: Tool, image: Path, out_dir: Path, *, scale: float | None = None) -> Path:
        image = Path(image).resolve()
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        before = _images(out_dir)
        with tempfile.TemporaryDirectory(prefix="input_", dir=out_dir.parent) as tmp:
            os.symlink(image, Path(tmp) / image.name)
            cmd = self.command(tool, Path(tmp), out_dir, scale)
            proc = subprocess.run(cmd, cwd=self.repo_root, capture_output=True, text=True)
        if proc.returncode != 0:
            raise ToolError(f"{tool.name} failed (exit {proc.returncode}) on {image}:\n"
                            f"{' '.join(cmd)}\n{proc.stderr[-4000:]}")
        produced = [p for p, t in _images(out_dir).items() if p not in before or t > before[p]]
        if len(produced) != 1:
            raise ToolError(f"{tool.name} wrote {len(produced)} images into {out_dir}, expected 1: "
                            f"{sorted(p.name for p in produced)}")
        return produced[0]
