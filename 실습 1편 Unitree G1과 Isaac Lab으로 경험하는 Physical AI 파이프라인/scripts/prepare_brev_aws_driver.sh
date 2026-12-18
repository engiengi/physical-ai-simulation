#!/usr/bin/env bash
# Repair only the checked AWS DLAMI 595 -> 580 configuration, before GPU work.
set -euo pipefail
DRIVER_VERSION=580.126.20
CURRENT=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)
if [[ "$CURRENT" == "$DRIVER_VERSION" ]]; then nvidia-smi; exit 0; fi
[[ "${1:-}" == --execute ]] || { echo 'Plan: pin AWS Ubuntu 22.04 DLAMI driver 595.112.13 to 580.126.20. Stop GPU applications and containers, then pass --execute.'; exit 0; }
. /etc/os-release
[[ "$ID" == ubuntu && "$VERSION_ID" == 22.04 && "$CURRENT" == 595.112.13 ]]
[[ -f /opt/aws/dlami/bin/nvidia-kmod-load.sh ]]
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || { echo 'Stop GPU applications first.'; exit 1; }
if command -v docker >/dev/null; then
 [[ -z "$(docker ps -q)" ]] || { echo 'Stop running containers first.'; exit 1; }
fi
CACHE="$HOME/.cache/physical-ai-driver"
mkdir -p "$CACHE"
RUN="$CACHE/NVIDIA-Linux-x86_64-$DRIVER_VERSION.run"
curl -fL --retry 3 "https://us.download.nvidia.com/tesla/$DRIVER_VERSION/NVIDIA-Linux-x86_64-$DRIVER_VERSION.run" -o "$RUN"
printf '%s  %s\n' a055dbeae72438f20335b41929a060148c82c69d2147c0d922660e8c5a265eb1 "$RUN" | sha256sum -c -
sudo apt-get install -y dkms build-essential "linux-headers-$(uname -r)"
sudo systemctl mask nvidia-kmod-load.service
sudo systemctl stop nvidia-cdi-refresh.path nvidia-cdi-refresh.service nvidia-dcgm nvidia-persistenced docker.service docker.socket || true
# The DLAMI unit starts after Docker; the vendor Before=Docker drop-in conflicts.
if grep -q 'After=.*docker.service' /etc/systemd/system/nvidia-cdi-refresh.service 2>/dev/null; then
 sudo mkdir -p /etc/systemd/system/nvidia-cdi-refresh.service.d
 sudo touch /etc/systemd/system/nvidia-cdi-refresh.service.d/10-container-engines.conf
 sudo systemctl daemon-reload
fi
sudo dkms remove nvidia-open/595.112.13 --all
for module in gdrdrv efa_nv_peermem nvidia_fs nvidia_uvm nvidia_drm nvidia_modeset nvidia; do
 if [[ -d "/sys/module/$module" ]]; then sudo modprobe -r "$module"; fi
done
sudo sh "$RUN" --silent --accept-license --no-questions --ui=none --kernel-module-type=open --no-cc-version-check
sudo dkms install nvidia/$DRIVER_VERSION -k "$(uname -r)" --force
sudo update-initramfs -u
sudo modprobe nvidia
sudo modprobe nvidia_uvm
sudo modprobe nvidia_modeset
sudo modprobe nvidia_drm
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
# Refresh the runtime directory too; Docker can read a stale second CDI spec.
if [[ -d /var/run/cdi ]]; then sudo cp /etc/cdi/nvidia.yaml /var/run/cdi/nvidia.yaml; fi
sudo systemctl reset-failed docker
sudo systemctl start docker
nvidia-smi
printf '%s\n' 'Driver installed. Reboot, reconnect and verify nvidia-smi before starting the simulator.'
