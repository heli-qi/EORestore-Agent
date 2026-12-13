<h1 align="center">EORestore-Agent</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2610.06196"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b" alt="Paper"></a>
  <a href="https://huggingface.co/datasets/qiheli1998/EORestore-Agent"><img src="https://img.shields.io/badge/Data%20and%20weights-Hugging%20Face-ffd21e" alt="Data and weights"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-3da639" alt="License"></a>
</p>

Inference code for EORestore-Agent, an agent that restores remote sensing images with composite
degradations. It perceives the degradation types in the current image, merges the tool pools of the
active types, scores every candidate with a relative quality scorer, and accepts a step only under
the Pareto criterion, otherwise it abstains.

The test data and our weights are on [Hugging Face](https://huggingface.co/datasets/qiheli1998/EORestore-Agent).

## Contents

| Path | Content |
|---|---|
| `eorestore/` | The agent: perception, merged candidate pool, relative quality scorer, Pareto criterion and abstention, stopping rule |
| `tools/` | One wrapper per restoration tool |
| `scripts/` | Third-party setup, weight download, evaluation, LoRA merge, the perception server |
| `envs/` | Exact package versions of the seven environments |
| `examples/` | The minimal example |
| `tests/` | Tests of the loop and the metrics |

## Installation

Create the seven environments. Each file in `envs/` lists the exact packages we used on Linux x86_64
with NVIDIA GPUs:

```bash
conda create -n eorestore python=3.12 -y && conda run -n eorestore pip install -r envs/eorestore.txt
conda create -n eorestore-cloud python=3.12 -y && conda run -n eorestore-cloud pip install -r envs/eorestore-cloud.txt
conda create -n eorestore-haze python=3.10 -y && conda run -n eorestore-haze pip install -r envs/eorestore-haze.txt
conda create -n eorestore-ada4dir python=3.10 -y && conda run -n eorestore-ada4dir pip install -r envs/eorestore-ada4dir.txt
conda create -n eorestore-sr python=3.10 -y && conda run -n eorestore-sr pip install -r envs/eorestore-sr.txt
conda create -n eorestore-vlm python=3.12 -y && conda run -n eorestore-vlm pip install -r envs/eorestore-vlm.txt
conda install -n eorestore-vlm -c conda-forge gcc=13.4.0 gxx=13.4.0 -y
conda create -n eorestore-merge python=3.11 -y && conda run -n eorestore-merge pip install -r envs/eorestore-merge.txt
```

The perception server builds CUDA kernels when it starts. It needs a CUDA toolkit, which the pip
packages do not include, and a C++20 compiler. We used CUDA 12.8 with `CUDA_HOME` pointing to it, and
the `conda install` line above adds GCC 13.4.

Check out the third-party code at the commits we used and download our weights:

```bash
scripts/setup_third_party.sh
conda run -n eorestore python scripts/download_weights.py fetch
```

DINOv3 and the weights of the third-party tools are not redistributed. Request DINOv3 from Meta
through the [DINOv3 repository](https://github.com/facebookresearch/dinov3) and put
`dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth` in `weights/dinov3/`. Download the other weights from
the sources in [docs/third_party.md](docs/third_party.md) and put each file in
`weights/third_party/<tool>/`, where `<tool>` is the tool's folder in `tools/`. Then check that every
file is in place and identical to the one we used:

```bash
conda run -n eorestore python scripts/download_weights.py check
```

Qwen3.5-9B is not redistributed either. The last step downloads it from Hugging Face
([Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)) and merges the LoRA adapter into it:

```bash
conda run -n eorestore-merge llamafactory-cli export scripts/merge_lora.yaml
```

## Quick start

Start the perception model in one shell and keep it running. In a second shell, restore one degraded
tile of the synthetic benchmark. The script prints where it wrote the trajectory log and the result:

```bash
conda activate eorestore-vlm && scripts/serve_perception.sh
conda activate eorestore && examples/run_example.sh
```

## Evaluation

With the perception model running and the `eorestore` environment active:

```bash
hf download qiheli1998/EORestore-Agent --repo-type dataset --include "synthetic_benchmark/*" --include "real_pairs/*" --local-dir data

# Synthetic benchmark. MDRS is the folder where the "MDRS test" archive from the Dataset section of the
# Ada4DIR README is unpacked, the one that holds test/clean/.
for chain in $(ls data/synthetic_benchmark/images); do
  python scripts/run_agent.py data/synthetic_benchmark/images/$chain --out results/synthetic/$chain
done
python scripts/eval_synthetic.py results/synthetic --benchmark data/synthetic_benchmark --mdrs-root MDRS

# Real Sentinel-2 pairs
python scripts/run_agent.py data/real_pairs/input --out results/real
python scripts/eval_real.py results/real/final --pairs data/real_pairs
```

The evaluation settings are described in the paper.

## Tools

The trajectory logs use the code names below.

| Type (code name) | Tool (paper name, code name) |
|---|---|
| Cloud (`cloud`) | SpA-GAN (`spagan`), ACA-CRNet (`acacrnet`), MSDA-CR (`ddpmenhance`), TGPNet (`tgpnet`) |
| Haze (`haze`) | DehazeFormer (`dehazeformer`), PSMB-Net (`psmbnet`), RSDformer (`rsdformer`), AU-Net (`aunet`), Ada4DIR<sub>h</sub> (`ada4dir_dehaze`), Restormer<sub>h</sub> (`restormer_dehaze`) |
| Noise (`noise`) | Ada4DIR<sub>n</sub> (`ada4dir_denoise`), Restormer<sub>n</sub> (`restormer_denoise`) |
| Blur (`blur`) | Ada4DIR<sub>b</sub> (`ada4dir_deblur`), Restormer<sub>b</sub> (`restormer_deblur`) |
| Low light (`dark`) | Ada4DIR<sub>l</sub> (`ada4dir_lowlight`), Restormer<sub>l</sub> (`restormer_lowlight`) |
| Low resolution (`sr`) | FunSR (`funsr`) |

Ada4DIR<sub>h,n,b,l</sub> and Restormer<sub>h,n,b,l</sub> are models that we train, each on images
of one degradation type (haze, noise, blur, or low light) from the MDRS-Landsat training split. All
other tools use publicly released weights.

## Data and weights

The test data and our weights are on [Hugging Face](https://huggingface.co/datasets/qiheli1998/EORestore-Agent).
The dataset card lists the license of each item.

The synthetic benchmark derives from MDRS-Landsat, whose clean images come from RS-Haze, released with
DehazeFormer, which is built from Landsat 8 imagery courtesy of the U.S. Geological Survey. The real
pairs contain modified Copernicus Sentinel data 2017–2021.

## Citation

```bibtex
@misc{qi2026eorestore,
  title         = {EORestore-Agent: Fidelity-Guided Agentic Restoration of Remote Sensing Images with Composite Degradations},
  author        = {Qi, Heli and Zhou, Zeqi and Yi, Jingjun and Liu, Kunyi and Lihe, Ziyang and Wang, Junjue and Yoshie, Osamu and Yokoya, Naoto},
  year          = {2026},
  eprint        = {2610.06196},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2610.06196}
}
```

## License

Released under the MIT License. Copyright (c) 2026 The EORestore-Agent Authors. See [LICENSE](LICENSE).

`tools/restormer/restormer_arch.py` comes from Restormer and keeps its MIT license, in
[tools/restormer/LICENSE.Restormer.md](tools/restormer/LICENSE.Restormer.md). The scorer weights
follow the DINOv3 License, reproduced in [LICENSE-DINOv3.md](LICENSE-DINOv3.md).
