#!/usr/bin/env bash
set -euo pipefail
p="$(cd "$(dirname "$0")/../../../.." && pwd)/geneval-assets"
mkdir -p "$p"
rm -f -- "$p/setup-evaluator.status"
trap 'code=$?; printf "%s\n" "$code" > "$p/setup-evaluator.status.partial"; mv "$p/setup-evaluator.status.partial" "$p/setup-evaluator.status"' EXIT

# OpenCV used by the pinned detector loads libGL. The base server image may omit it.
if ! /usr/bin/python3 -c 'import ctypes; ctypes.CDLL("libGL.so.1")' 2>/dev/null; then
    apt-get update
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libgl1
fi

py=/usr/local/miniconda3/envs/lazyvar-geneval/bin/python
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
unset PIP_EXTRA_INDEX_URL
if ! test -x "$py"; then /usr/local/miniconda3/bin/conda create -y -n lazyvar-geneval --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main python=3.10 pip; fi
"$py" - <<'PY' > "$p/torch.urls"
import re, urllib.request, urllib.parse
for package,version in [('torch','2.0.1'),('torchvision','0.15.2')]:
    url='https://download.pytorch.org/whl/cu118/'+package+'/'
    with urllib.request.urlopen(url,timeout=45) as f: page=f.read().decode()
    href=next(x for x in re.findall('href="([^"]+)"',page) if package+'-'+version+'+cu118-cp310-cp310-linux_x86_64.whl#sha256=' in urllib.parse.unquote(x))
    parts=urllib.parse.urlsplit(href)
    print('https://mirrors.nju.edu.cn/pytorch/whl/cu118/'+parts.path.split('/')[-1]+'#'+parts.fragment)
PY
mmcv=https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.0/mmcv_full-1.7.2-cp310-cp310-manylinux1_x86_64.whl
"$py" -m pip install --progress-bar off --retries 3 --timeout 60 -r "$p/torch.urls" 'numpy==1.26.4' 'setuptools==75.8.2' 'yapf==0.40.1' 'mmdet==2.28.2' 'pandas<3' 'open-clip-torch==2.20.0' 'opencv-python-headless==4.10.0.84' 'scipy==1.11.4' 'scikit-learn==1.4.2' "$mmcv"
"$py" -m pip install --progress-bar off --no-deps 'clip-benchmark==1.4.0'
"$py" -c 'import torch, torchvision, mmcv.ops, mmdet.apis, open_clip; from clip_benchmark.metrics import zeroshot_classification; print("scorer imports OK", torch.__version__)'
