#!/usr/bin/env bash
# Check out the third-party projects at the commits we used into third_party/ (or $EORESTORE_THIRD_PARTY)
# and apply the two small patches in tools/funsr/ and tools/rsdformer/.
#
#   scripts/setup_third_party.sh
#
# Running it again puts every checkout back at its commit, with the patch applied; local changes to
# the files tracked in those checkouts are discarded.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${EORESTORE_THIRD_PARTY:-$ROOT/third_party}"
mkdir -p "$DEST"

checkout() {  # folder url commit [patch]
  local name=$1 url=$2 commit=$3 patch=${4:-}
  local dir="$DEST/$name"
  if [ -e "$dir" ] && [ ! -d "$dir/.git" ]; then
    echo "error: $dir exists but is not a git checkout; move it away and run again" >&2
    exit 1
  fi
  if [ -d "$dir/.git" ]; then
    git -C "$dir" fetch --quiet origin
  else
    git clone --quiet "$url" "$dir"
  fi
  git -C "$dir" checkout --quiet --force --detach "$commit"
  if [ -n "$patch" ]; then
    git -C "$dir" apply "$ROOT/$patch"
  fi
  echo "$name @ ${commit:0:12}${patch:+ + $patch}"
}

checkout SpA-GAN_for_cloud_removal https://github.com/Penn000/SpA-GAN_for_cloud_removal.git \
  63f986682cbcd9ebe4dbd5fa1feaa4350f99efa1
checkout ACA-CRNet https://github.com/huangwenwenlili/ACA-CRNet.git \
  1f5860e99bb0d3b9198a7d4644fb9cf94360a722
checkout DDPM-Enhancement-for-Cloud-Removal https://github.com/littlebeen/DDPM-Enhancement-for-Cloud-Removal.git \
  3253b6804205355e8de66957e19d544ea17c28ce
checkout TGPNet https://github.com/huangwenwenlili/TGPNet.git \
  d319cc2e15cb0fe17c0c4012b69ae22e95d6f514
checkout DehazeFormer https://github.com/IDKiro/DehazeFormer.git \
  5af7c34d6f8e0784a88a2132a7add296bf99ca9c
checkout PSMB-Net https://github.com/thislzm/PSMB-Net.git \
  bbc0c7624baaa0fbfa23d1c630ffa3e7af8305de
checkout RSDformer-GRSL2024 https://github.com/MingTian99/RSDformer-GRSL2024.git \
  8182558d9bf42e211a588fa0a3bef526bca4f8b5 tools/rsdformer/upstream.patch
checkout Dehazing_Network_AU-Net https://github.com/Dudujia160918/Dehazing_Network_AU-Net.git \
  7c2bb9c815a6af7bc6d4170a9c109a1d4e94b59b
checkout Ada4DIR https://github.com/colacomo/Ada4DIR.git \
  da439912347b31111a5ade52bde96a35c8d3a575
checkout FunSR https://github.com/KyanChen/FunSR.git \
  58d3c985320e0b2fab6e0e9ab25b476f080a4d1a tools/funsr/upstream.patch
checkout dinov3 https://github.com/facebookresearch/dinov3.git \
  6876159a11b4df116f30f667f8c9888617df0751
