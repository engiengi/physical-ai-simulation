#!/usr/bin/env bash
# Dedicated lesson-5 directory. No cloud creation, driver changes or deletion.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export WAM_ROOT="$PWD"
# Conda's installer rejects spaces. Keep its real prefix outside the Korean
# course path and expose it at the familiar project-local path.
export WAM_ENV_STORE="${WAM_ENV_STORE:-$HOME/.local/share/physical-ai/lesson05}"
[[ "$WAM_ENV_STORE" != *" "* ]] || { echo 'WAM_ENV_STORE must not contain spaces'; exit 1; }
mkdir -p "$WAM_ENV_STORE"
export WAM_RUN="${WAM_RUN:-lecture05_01}"
export WAM_OUT="$WAM_ROOT/outputs/runs/$WAM_RUN"
export PIP_CACHE_DIR="$WAM_ROOT/.cache/pip"
export UV_CACHE_DIR="$WAM_ROOT/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$WAM_ROOT/.cache/uv-python"
mkdir -p "$WAM_OUT/runtime"
[[ "$(uname -m)" == x86_64 ]] || { echo 'x86_64 Linux required'; exit 1; }
. /etc/os-release
[[ "$ID" == ubuntu && "$VERSION_ID" == 22.04 ]] || { echo 'Use the validated Ubuntu 22.04 x86_64 environment'; exit 1; }
case "${1:-plan}" in
  common)
    sudo -n apt-get update
    sudo -n apt-get install -y git git-lfs rsync curl ffmpeg unzip python3-venv python3-dev \
      build-essential gcc-11 g++-11 cmake ninja-build pkg-config libgl1 libegl1 libglib2.0-0 \
      libglvnd0 libvulkan1 vulkan-tools libxrandr2 libxinerama1 libxcursor1 libxi6 libxt6 libglu1-mesa
    PIP_CONSTRAINT="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve().as_uri())' "$WAM_ROOT/scripts/constraints_common_x86.txt")" bash scripts/install_common.sh
    .venv_lab/bin/python -m pip install uv==0.12.11
    .venv_lab/bin/python src/wam/setup/manage.py openwam --clone-only --execute
    ;;
  simulator)
    .venv_lab/bin/python src/wam/setup/prepare_dreamzero_sim.py \
      --output "$WAM_OUT/runtime/sim_preparation.json" --execute
    bash scripts/install_dreamzero_sim.sh --execute
    ;;
  openwam)
    if [[ ! -x .conda/bin/conda ]]; then
      mkdir -p .cache/installers
      WAM_MINIFORGE=Miniforge3-26.7.2-0-Linux-x86_64.sh
      curl -fL "https://github.com/conda-forge/miniforge/releases/download/26.7.2-0/$WAM_MINIFORGE" \
        -o ".cache/installers/$WAM_MINIFORGE"
      curl -fL "https://github.com/conda-forge/miniforge/releases/download/26.7.2-0/$WAM_MINIFORGE.sha256" \
        -o ".cache/installers/$WAM_MINIFORGE.sha256"
      (cd .cache/installers && sha256sum -c "$WAM_MINIFORGE.sha256")
      bash ".cache/installers/$WAM_MINIFORGE" -b -p "$WAM_ENV_STORE/miniforge"
      ln -s "$WAM_ENV_STORE/miniforge" "$WAM_ROOT/.conda"
    fi
    export PATH="$WAM_ROOT/.conda/bin:$PATH"
    PIP_CONSTRAINT="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve().as_uri())' "$WAM_ROOT/scripts/constraints_openwam_x86.txt")" \
      bash scripts/install_openwam.sh --env-name wam_openwam_lecture05 --python-version 3.10.21 --execute
    ;;
  libero)
    CONDA_BIN="$WAM_ROOT/.conda/bin/conda" \
      LIBERO_ENV_PREFIX="$WAM_ENV_STORE/libero" LIBERO_PATH="$WAM_ROOT/external/libero" \
      bash external/openwam/benchmarks/libero/setup_env.sh
    [[ -e .venv_libero ]] || ln -s "$WAM_ENV_STORE/libero" .venv_libero
    ;;
  toolkit)
    if [[ ! -x /usr/local/cuda-12.8/bin/nvcc ]]; then
      . /etc/os-release
      [[ "$ID" == ubuntu && ( "$VERSION_ID" == 22.04 || "$VERSION_ID" == 24.04 ) ]] || {
        echo 'Select CUDA repository for this OS manually'; exit 1;
      }
      WAM_UBUNTU="ubuntu${VERSION_ID//./}"
      mkdir -p .cache/installers
      curl -fL "https://developer.download.nvidia.com/compute/cuda/repos/$WAM_UBUNTU/x86_64/cuda-keyring_1.1-1_all.deb" \
        -o .cache/installers/cuda-keyring.deb
      sudo -n dpkg -i .cache/installers/cuda-keyring.deb
      sudo -n apt-get update
      sudo -n apt-get install -y cuda-toolkit-12-8
    fi
    /usr/local/cuda-12.8/bin/nvcc --version
    ;;
  robotwin)
    export PATH="$WAM_ROOT/.conda/bin:$PATH"
    if [[ ! -x .venv_robotwin/bin/python ]]; then
      conda create -y --prefix "$WAM_ENV_STORE/robotwin" python=3.10.21 pip
      ln -s "$WAM_ENV_STORE/robotwin" .venv_robotwin
    fi
    .venv_robotwin/bin/python -m pip install torch==2.7.1 torchvision==0.22.1 \
      --index-url https://download.pytorch.org/whl/cu128
    .venv_robotwin/bin/python -m pip install -r scripts/requirements_robotwin_blackwell.txt
    if [[ ! -d external/robotwin_eval ]]; then
      git clone https://github.com/RoboTwin-Platform/RoboTwin.git external/robotwin_eval
      git -C external/robotwin_eval checkout --detach 0aeea2d669c0f8516f4d5785f0aa33ba812c14b4
    fi
    [[ "$(git -C external/robotwin_eval rev-parse HEAD)" == 0aeea2d669c0f8516f4d5785f0aa33ba812c14b4 ]]
    if [[ ! -d external/robotwin_eval/envs/curobo ]]; then
      git clone --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git external/robotwin_eval/envs/curobo
    fi
    [[ "$(git -C external/robotwin_eval/envs/curobo rev-parse HEAD)" == d64c4b005459db10c5dd867d8b30a87d5bda9bdb ]]
    # Warp 1.13 exposes Torch device conversion at the top level.
    if ! git -C external/robotwin_eval/envs/curobo apply --reverse --check "$WAM_ROOT/scripts/curobo_warp13.patch" 2>/dev/null; then
      git -C external/robotwin_eval/envs/curobo apply --check "$WAM_ROOT/scripts/curobo_warp13.patch"
      git -C external/robotwin_eval/envs/curobo apply "$WAM_ROOT/scripts/curobo_warp13.patch"
    fi
    export CUDA_HOME=/usr/local/cuda-12.8
    "$CUDA_HOME/bin/nvcc" --version
    export PATH="$CUDA_HOME/bin:$PATH"
    # Some VM images point gcc at 12 but only ship g++/cc1plus for 11.
    export CC=/usr/bin/gcc-11
    export CXX=/usr/bin/g++-11
    [[ -x "$CC" && -x "$CXX" ]] || { echo 'Install gcc-11 and g++-11 first'; exit 1; }
    export TORCH_CUDA_ARCH_LIST="$(.venv_robotwin/bin/python -c 'import torch; a,b=torch.cuda.get_device_capability(0); print(f"{a}.{b}")')"
    export MAX_JOBS=4
    .venv_robotwin/bin/python -m pip install --no-build-isolation --no-deps -e external/robotwin_eval/envs/curobo
    for WAM_PATCH in robotwin_denoiser robotwin_fixed_instructions robotwin_camera_shader; do
      if git -C external/robotwin_eval apply --reverse --check "$WAM_ROOT/scripts/$WAM_PATCH.patch"; then
        echo "Already applied: $WAM_PATCH"
      else
        git -C external/robotwin_eval apply --check --unidiff-zero "$WAM_ROOT/scripts/$WAM_PATCH.patch"
        git -C external/robotwin_eval apply --unidiff-zero "$WAM_ROOT/scripts/$WAM_PATCH.patch"
      fi
    done
    .venv_lab/bin/hf download TianxingChen/RoboTwin2.0 --repo-type dataset \
      --revision 785feb15aa4a4f532395ad2b1d2be5f28cb561ad --local-dir external/robotwin_eval/assets \
      background_texture.zip embodiments.zip objects.zip
    for WAM_ZIP in background_texture embodiments objects; do
      unzip -n "external/robotwin_eval/assets/$WAM_ZIP.zip" -d external/robotwin_eval/assets
    done
    (cd external/robotwin_eval && "$WAM_ROOT/.venv_robotwin/bin/python" script/update_embodiment_config_path.py)
    ;;
  *) echo 'Usage: bash scripts/bootstrap_learner_x86.sh common|simulator|openwam|libero|toolkit|robotwin';;
esac
