#!/usr/bin/env bash
# Install the compiler/toolkit, never the NVIDIA driver meta-package.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ ! -x /usr/local/cuda-12.9/bin/nvcc ]]; then
  . /etc/os-release
  [[ "$ID" == ubuntu && ( "$VERSION_ID" == 22.04 || "$VERSION_ID" == 24.04 ) ]] || {
    echo 'This installer requires Ubuntu 22.04/24.04 x86_64'; exit 1;
  }
  [[ "$(uname -m)" == x86_64 ]]
  mkdir -p .cache/installers
  curl -fL "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${VERSION_ID//./}/x86_64/cuda-keyring_1.1-1_all.deb" \
    -o .cache/installers/dreamzero-cuda-keyring.deb
  sudo -n dpkg -i .cache/installers/dreamzero-cuda-keyring.deb
  sudo -n apt-get update
  WAM_APT_OPTIONS=()
  if ! apt-cache policy cuda-toolkit-12-9 | grep -Eq 'Candidate: [0-9]'; then
    # Some cloud images disable the NVIDIA repository globally. Limit the
    # release override to this toolkit command; retain all system pin files.
    WAM_APT_OPTIONS=(-o APT::Default-Release=o=NVIDIA)
  fi
  apt-get -s "${WAM_APT_OPTIONS[@]}" install cuda-toolkit-12-9 > .cache/installers/dreamzero-toolkit-plan.txt
  if grep -Eq '^(Inst|Remv) (nvidia-|libnvidia-|linux-)' .cache/installers/dreamzero-toolkit-plan.txt; then
    echo 'Toolkit plan would change driver/kernel packages; installation stopped.'
    exit 1
  fi
  sudo -n apt-get "${WAM_APT_OPTIONS[@]}" install -y cuda-toolkit-12-9
fi
/usr/local/cuda-12.9/bin/nvcc --version
