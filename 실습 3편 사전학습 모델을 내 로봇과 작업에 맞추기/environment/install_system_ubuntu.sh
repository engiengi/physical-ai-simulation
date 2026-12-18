#!/usr/bin/env bash
set -euo pipefail

sudo apt-get update
sudo apt-get install -y ca-certificates git curl unzip rsync ffmpeg python3-venv python3-dev \
  build-essential cmake pkg-config libexpat1 libfontconfig1-dev fonts-dejavu-core libmagickwand-dev libglfw3 libgl1 libegl1

echo 'System packages ready. Run environment/install_python.sh before environment/install.sh.'
