#!/usr/bin/env bash
set -eu
p="$(cd "$(dirname "$0")/../../../.." && pwd)/geneval-assets"
mkdir -p "$p"
rm -f -- "$p/detector-weight.status"
trap 'code=$?; printf "%s\n" "$code" > "$p/detector-weight.status.partial"; mv "$p/detector-weight.status.partial" "$p/detector-weight.status"' EXIT
m=mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco
if test -s "$p/$m.pth" && sha256sum "$p/$m.pth" | grep -q '^743b7d99'; then exit 0; fi
curl -fLsS --retry 3 --connect-timeout 12 --max-time 1000 "https://download.openmmlab.com/mmdetection/v2.0/mask2former/$m/${m}_20220504_001756-743b7d99.pth" -o "$p/$m.part"
sha256sum "$p/$m.part" | grep -q '^743b7d99'
mv "$p/$m.part" "$p/$m.pth"
