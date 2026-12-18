#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
failures=0

section() {
    printf '\n[%s]\n' "$1"
}

command_value() {
    local label="$1"
    shift
    printf '%-28s ' "${label}:"
    if command -v "$1" >/dev/null 2>&1; then
        "$@" 2>&1 || true
    else
        echo "NOT FOUND"
    fi
}

section "Operating system"
if [[ -r /etc/os-release ]]; then
    # shellcheck disable=SC1091
    . /etc/os-release
    echo "OS: ${PRETTY_NAME:-unknown}"
fi
echo "Kernel / architecture: $(uname -srmo)"
echo "CPU: $(lscpu 2>/dev/null | awk -F: '/Model name/ {sub(/^[ \t]+/, "", $2); print $2; exit}')"
echo "Logical CPUs: $(getconf _NPROCESSORS_ONLN 2>/dev/null || echo unknown)"
awk '/MemTotal/ {printf "System RAM: %.1f GiB\n", $2/1024/1024}' /proc/meminfo 2>/dev/null || true

section "NVIDIA GPU"
if command -v nvidia-smi >/dev/null 2>&1 && \
   gpu_rows="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null)" && \
   [[ -n "${gpu_rows}" ]]; then
    echo "GPU / VRAM / driver:"
    echo "${gpu_rows}"
    driver_version="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1)"
    min_vram_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sort -n | head -n 1)"
    nvidia_ok=1
else
    nvidia_ok=0
    echo "nvidia-smi: FAILED"
    echo "PCI display devices:"
    lspci -nn 2>/dev/null | grep -Ei 'vga|3d|display' || echo "  unavailable"
    driver_version="$(modinfo -F version nvidia 2>/dev/null || true)"
    min_vram_mib=""
    echo "Loaded NVIDIA module: ${driver_version:-unavailable}"
    echo "NVIDIA device nodes:"
    if [[ -e /dev/nvidiactl ]] || compgen -G '/dev/nvidia[0-9]*' >/dev/null; then
        ls -l /dev/nvidiactl /dev/nvidia[0-9]* 2>/dev/null || true
    else
        echo "  none"
    fi
    failures=$((failures + 1))
fi

if [[ -n "${driver_version:-}" ]] && dpkg --compare-versions "${driver_version}" lt 580.95.05; then
    echo "Requirement warning: driver ${driver_version} < current Isaac Sim/Teleop minimum 580.95.05"
    failures=$((failures + 1))
fi
if [[ -n "${min_vram_mib:-}" ]] && (( min_vram_mib < 16384 )); then
    echo "Requirement warning: ${min_vram_mib} MiB VRAM < current Isaac Sim 6.0 minimum 16384 MiB"
    failures=$((failures + 1))
fi

section "CUDA"
if command -v nvcc >/dev/null 2>&1; then
    nvcc --version | tail -n 1
else
    echo "Host nvcc: NOT FOUND (not required when Docker is healthy)"
fi

section "Docker"
command_value "Docker CLI" docker --version
if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    docker_ok=1
    docker info --format 'Docker server: {{.ServerVersion}}'
    docker info --format 'Runtimes: {{range $name, $runtime := .Runtimes}}{{$name}} {{end}}'
    docker info --format 'Default runtime: {{.DefaultRuntime}}'
else
    docker_ok=0
    echo "Docker daemon access: FAILED"
    [[ -S /var/run/docker.sock ]] && ls -l /var/run/docker.sock
    failures=$((failures + 1))
fi

section "NVIDIA Container Toolkit"
if command -v nvidia-ctk >/dev/null 2>&1; then
    toolkit_ok=1
    nvidia-ctk --version
elif dpkg-query -W 'nvidia-container-toolkit' >/dev/null 2>&1; then
    toolkit_ok=1
    dpkg-query -W -f='${Package} ${Version}\n' 'nvidia-container-toolkit*' 2>/dev/null
else
    toolkit_ok=0
    echo "NVIDIA Container Toolkit: NOT FOUND"
    failures=$((failures + 1))
fi

section "Storage"
df -h "${PROJECT_ROOT}"
available_kib="$(df -Pk "${PROJECT_ROOT}" | awk 'NR == 2 {print $4}')"
if [[ "${available_kib}" =~ ^[0-9]+$ ]] && (( available_kib < 50 * 1024 * 1024 )); then
    echo "Requirement warning: less than the Isaac Sim minimum 50 GiB is available."
    failures=$((failures + 1))
fi

section "Project"
echo "Project root: ${PROJECT_ROOT}"
if [[ -d "${PROJECT_ROOT}/external/IsaacLab-Arena/.git" ]]; then
    echo "Arena branch: $(git -C "${PROJECT_ROOT}/external/IsaacLab-Arena" branch --show-current)"
    echo "Arena commit: $(git -C "${PROJECT_ROOT}/external/IsaacLab-Arena" rev-parse HEAD)"
    git -C "${PROJECT_ROOT}/external/IsaacLab-Arena" submodule status | sed 's/^/  /'
else
    echo "Arena dependency: NOT SET UP (run scripts/setup_arena.sh)"
fi
find "${PROJECT_ROOT}" -maxdepth 2 -type f \
    -not -path '*/external/*' -printf '  %P\n' 2>/dev/null | sort

section "Readiness"
if (( failures == 0 && nvidia_ok == 1 && docker_ok == 1 && toolkit_ok == 1 )); then
    echo "Docker GPU prerequisite check: PASS"
    echo "Next: start the official Arena container and verify GPU access inside it."
else
    echo "Docker GPU prerequisite check: BLOCKED (${failures} issue(s))"
    echo "Do not download images, datasets, or models until the items above are fixed."
fi

# A non-zero status makes this useful in automation while all diagnostics still print.
exit "${failures}"
