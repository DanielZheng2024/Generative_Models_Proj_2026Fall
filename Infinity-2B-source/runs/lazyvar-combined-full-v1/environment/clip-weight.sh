#!/usr/bin/env bash
set -eu
p="$(cd "$(dirname "$0")/../../../.." && pwd)/geneval-assets"
mkdir -p "$p/clip"
rm -f -- "$p/clip-weight.status"
trap 'code=$?; printf "%s\n" "$code" > "$p/clip-weight.status.partial"; mv "$p/clip-weight.status.partial" "$p/clip-weight.status"' EXIT
hash=b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836
name=ViT-L-14.pt
if test -s "$p/clip/$name" && printf '%s  %s\n' "$hash" "$p/clip/$name" | sha256sum -c -; then exit 0; fi
for src in https://openaipublic.blob.core.windows.net https://openaipublic.azureedge.net; do
 if curl -fLsS --connect-timeout 15 --speed-time 60 --speed-limit 20000 --max-time 1200 "$src/clip/models/$hash/$name" -o "$p/clip/$name.part" && printf '%s  %s\n' "$hash" "$p/clip/$name.part" | sha256sum -c -; then
   mv "$p/clip/$name.part" "$p/clip/$name"; exit 0
 fi
done
exit 1
