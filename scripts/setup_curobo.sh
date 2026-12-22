#!/usr/bin/env bash
# Install only the separate cuRobo environment; existing runtimes are read-only.
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
curobo_lab="${CUROBO_LAB:-/home/user/piper-curobo-lab}"
graspgenx_lab="${GRASPGENX_LAB:-/home/user/piper-graspgenx-lab}"
uv_binary="$graspgenx_lab/bootstrap/bin/uv"
mkdir -p "$curobo_lab"
if [[ ! -d "$curobo_lab/source/.git" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/NVlabs/curobo.git "$curobo_lab/source"
    git -C "$curobo_lab/source" checkout 78fd485fa82d9b9a063fb4985e371814587e666a
fi
python3 -m venv --without-pip "$curobo_lab/.venv"
"$curobo_lab/.venv/bin/python" - "$graspgenx_lab" <<'PY'
import pathlib,sys,sysconfig
base=pathlib.Path(sys.argv[1])
site=next((base/'.venv/lib').glob('python*/site-packages'))
(pathlib.Path(sysconfig.get_paths()['purelib'])/'graspgenx_runtime.pth').write_text(str(site)+'\n')
PY
"$uv_binary" pip install --python "$curobo_lab/.venv/bin/python" --no-deps -e "$curobo_lab/source"
"$uv_binary" pip install --python "$curobo_lab/.venv/bin/python" \
    warp-lang==1.18.0 'cuda-core[cu12]==1.2.2' numpy-quaternion==2024.0.13 \
    setuptools-scm==10.3.4 ninja==1.13.2 numpy==2.2.6 scipy==1.15.3
"$curobo_lab/.venv/bin/python" -c 'import curobo,torch; print("cuRobo:",curobo.__version__,"GPU:",torch.cuda.get_device_name(0))'
