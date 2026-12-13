#!/usr/bin/env python3
"""Fetch our weights from Hugging Face and check every weight file the agent reads.

    python scripts/download_weights.py fetch    # our weights, from Hugging Face
    python scripts/download_weights.py check    # size and sha256 of every file listed below

`fetch` downloads the perception LoRA, the seven scorer members and the eight per-type tools
(Ada4DIR and Restormer for haze, noise, blur and low light) from the dataset
qiheli1998/EORestore-Agent into weights/.

The other files are not ours to redistribute. DINOv3 ViT-L/16 (SAT-493M) is released by Meta, and
the third-party tools use the weights released by their authors (see the README for the links).
`check` lists the exact files we ran (size and sha256) and where each one goes, so a copy can be
verified before use.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = Path(os.environ.get("EORESTORE_WEIGHTS", ROOT / "weights"))
HF_REPO = "qiheli1998/EORestore-Agent"

# path under weights/ -> (size in bytes, sha256, source)
OURS = "Hugging Face dataset " + HF_REPO
FILES: dict[str, tuple[int, str, str]] = {
    "perception_lora/adapter_config.json":
        (1132, "39179cd6c5cc64cc87d087cb0f98c2ea06de1756fb457509bd7fb0bb21813934", OURS),
    "perception_lora/adapter_model.safetensors":
        (346302176, "611fb48cdaa04f899ae6ca889efd14b8dfcd89a635d34a6a882cd3b200e7c494", OURS),
    "scorer/member_0.safetensors":
        (9569344, "8a4f9d97f0ca9f3ad2485db6f7a04694b1eb33038ee170bb9864b20c03e4a9f3", OURS),
    "scorer/member_1.safetensors":
        (9569344, "0d942cc35bae0ae1157212db7c2bf60a4775ebf8fab04b4511b908be971a7a33", OURS),
    "scorer/member_2.safetensors":
        (9569344, "0ad5875e4b14ab6e47b30bd1818eee9223a7ffd92904fadecacc1916b46958e6", OURS),
    "scorer/member_3.safetensors":
        (9569344, "cc58d1c8ed9dcd02c54d523cfcd1c652ca7c7c488fd97f202f9e7b6ff8c85756", OURS),
    "scorer/member_4.safetensors":
        (9569344, "86d90ee6f5227c164751b6897725cad0e40cd5d4c169fc038c90d2fcfe8ab44b", OURS),
    "scorer/member_5.safetensors":
        (9569344, "f300d42ee99e332072f19602f6c3c991f04e9e76e4fb73df20287624391c5db7", OURS),
    "scorer/member_6.safetensors":
        (9569344, "2102a9e8c12bf6360da4069f8fb3a728fd1d8a1e0a707e708a2d5fe6042801e0", OURS),
    "ada4dir/Ada4DIR_h.safetensors":
        (167058640, "f3dca7142b08d8b479bba5ee2219a9c5f2046f877215aa0a3b9fd21bb9b2192e", OURS),
    "ada4dir/Ada4DIR_n.safetensors":
        (167058640, "745d67179693c9f1cf583511815e4f07f7eb6b7bc367911e025a9476fb9a9c58", OURS),
    "ada4dir/Ada4DIR_b.safetensors":
        (167058640, "f2cf44c8e8e42f099f3eba660ac1ee4dd73cd8536b5f37b9b375ab72d6afe657", OURS),
    "ada4dir/Ada4DIR_l.safetensors":
        (167058640, "96687fe9db7711f7f96a47070aacfeeeaf868ce51f11b0da8c124f26f8729447", OURS),
    "restormer/Restormer_h.safetensors":
        (104489736, "faf31e3c61b1d82ec7b1d187dd8e104e1357b4d43ce97dbce135ff3952f9c36f", OURS),
    "restormer/Restormer_n.safetensors":
        (104489736, "5f8a6c906c958499afa721f278d4fda0adf064578c53896cfb09069f449f4088", OURS),
    "restormer/Restormer_b.safetensors":
        (104489736, "998a7fcd3bdc07ef41ac405af45acca5bafe1ac4a290afcb1609a600005d8415", OURS),
    "restormer/Restormer_l.safetensors":
        (104489736, "f5c5bba14d36779c4dd9f0502e154ed9a8edb5fb0de7d4bf238f3723fdcfd897", OURS),
    "dinov3/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth":
        (1213059235, "eadcf0ffc02418b6c22a885ea1a7aaeeef84fbf0f5bb4d0b7d1d36e68a964f48",
         "Meta, request it through https://github.com/facebookresearch/dinov3"),
    "third_party/spagan/gen_model_epoch_200.pth":
        (900689, "9706b2e29b331366b1b9b83288ac3d8568bc58efebe1b8dee66a696b99531744",
         "SpA-GAN repository: third_party/SpA-GAN_for_cloud_removal/pretrained_models/RICE2/"),
    "third_party/acacrnet/rice2.pth":
        (81620271, "6e65d992320d526bbb50829bf5a184ba597770e95c7712f92fd11fe4432608c7",
         "ACA-CRNet RICE2 model: https://pan.baidu.com/s/1__eaIT3MTz9k4qJRaXm_yw?pwd=bund"),
    "third_party/msdacr/mdsa2.pth":
        (16102571, "d35a57561c9f131af7a12990ec19500a7108f032fb61db045ac597128399b143",
         "MSDA-CR (RICE2): https://pan.baidu.com/s/1lyKRG67AxM5SZEj3mhTKWA, code bean"),
    "third_party/tgpnet/TGPNet.pth":
        (85252168, "3bd6a6ab28f20263476d593e6691a5c4257b2b6706c24cdf37942f329dc3e4d6",
         "TGPNet: https://pan.baidu.com/s/1kOaOteBnxZ0UAk_yCheqrQ?pwd=kupw"),
    "third_party/dehazeformer/dehazeformer-m.pth":
        (19414069, "3ff1b5d5249b9c9cdfcc651adfd31f4f261003de535309411c844c7a81db3b47",
         "DehazeFormer saved_models/rshaze: "
         "https://drive.google.com/drive/folders/1dy-0WLeEyc6cdaJILkvCP6MBm5dxb5VC"),
    "third_party/psmbnet/epoch_1542_27.47_0.946_moderate.pkl":
        (54449603, "d0f2bfccff71818c55e8313ad5c6a9e53a91a19da78c09a9b12a87a7d171c50f",
         "PSMB-Net: https://pan.baidu.com/s/10DkhgxYrU0aem6f_ALYHZQ?pwd=lzms"),
    "third_party/rsdformer/thick_haze.pth":
        (23162544, "5133eda6aee91cf2280fd40bb146ed07f35954823aad8f2e09eb27d61240d936",
         "RSDformer Sate_1K_Weights: "
         "https://drive.google.com/drive/folders/1Dbja877w0TWXDqw9WYVwnRQMl6V9DkaT"),
    "third_party/aunet/thin_model_350.pth":
        (31344071, "584412456349bc8af3631dfe51d779c758f5bd86212c1b2a50afa30ba149c0d6",
         "AU-Net repository: extract third_party/Dehazing_Network_AU-Net/saved_models/thin_model/"
         "thin_model_350.7z.001"),
    "third_party/funsr/AID_FunSR_RDN.pth":
        (366389373, "2cc7dfa9346e3197f1e56e39234eef4b95b5965d7c39a1a04772de5103caa61d",
         "FunSR: https://huggingface.co/spaces/KyanChen/FunSR/blob/main/pretrain/AID_FunSR_RDN.pth"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch() -> int:
    from huggingface_hub import snapshot_download

    if WEIGHTS != ROOT / "weights":
        raise SystemExit("fetch writes to the repository's weights/ folder; unset EORESTORE_WEIGHTS "
                         "or copy the files yourself")
    snapshot_download(HF_REPO, repo_type="dataset", local_dir=ROOT,
                      allow_patterns=["weights/perception_lora/*", "weights/scorer/*", "weights/ada4dir/*",
                                      "weights/restormer/*"])
    return check(only_ours=True)


def check(only_ours: bool = False) -> int:
    bad = 0
    for rel, (size, digest, source) in FILES.items():
        if only_ours and source != OURS:
            continue
        path = WEIGHTS / rel
        if not path.is_file():
            print(f"MISSING   weights/{rel}  ({source})")
            bad += 1
        elif path.stat().st_size != size or sha256(path) != digest:
            print(f"DIFFERENT weights/{rel}  (expected {size} bytes, sha256 {digest[:12]}...)")
            bad += 1
        else:
            print(f"ok        weights/{rel}")
    print("all files present and identical" if not bad else f"{bad} file(s) missing or different")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("fetch", "check"))
    a = ap.parse_args()
    return fetch() if a.command == "fetch" else check()


if __name__ == "__main__":
    sys.exit(main())
