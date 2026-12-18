#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
ARENA_ROOT="${ARENA_ROOT:-${PROJECT_ROOT}/external/IsaacLab-Arena}"
ARENA_REF="${ARENA_REF:-release/0.2.1}"
ARENA_COMMIT="8b4a3a47fc53de23e8205089d71109a2e2348acd"

if [[ ! -d "${ARENA_ROOT}/.git" ]]; then
    mkdir -p "$(dirname -- "${ARENA_ROOT}")"
    git clone --filter=blob:none --no-checkout --branch "${ARENA_REF}" \
        https://github.com/isaac-sim/IsaacLab-Arena.git "${ARENA_ROOT}"
    git -C "${ARENA_ROOT}" checkout --detach "${ARENA_COMMIT}"
fi

# A branch name alone does not freeze a reader's dependency version.
if [[ "$(git -C "${ARENA_ROOT}" rev-parse HEAD)" != "${ARENA_COMMIT}" ]]; then
    echo "ERROR: Expected validated Arena commit ${ARENA_COMMIT}." >&2
    echo "Preserve this checkout; do not reset existing local work." >&2
    exit 1
fi

current_branch="$(git -C "${ARENA_ROOT}" branch --show-current)"

# The upstream .gitmodules uses SSH URLs. Override them locally so students do
# not need GitHub SSH credentials. The commits remain pinned by Arena itself.
git -C "${ARENA_ROOT}" \
    -c submodule.submodules/IsaacLab.url=https://github.com/isaac-sim/IsaacLab.git \
    -c submodule.submodules/Isaac-GR00T.url=https://github.com/NVIDIA/Isaac-GR00T.git \
    submodule update --init --depth 1 submodules/IsaacLab submodules/Isaac-GR00T

# Keep the external checkout reproducible without vendoring the full upstream
# repository. This patch contains the headless camera recorder, metric export,
# background-container option, and DGX Spark ARM64 dependency branches used by
# the commands in this project.
# The runtime patch overlaps the base patch. Undo only our exact supplemental
# patch before checking the base, then reapply it below. User edits stay intact.
RUNTIME_PATCH="${PROJECT_ROOT}/patches/isaaclab-arena-learner-runtime.patch"
if git -C "$ARENA_ROOT" apply --reverse --check "$RUNTIME_PATCH" >/dev/null 2>&1; then
    git -C "$ARENA_ROOT" apply --reverse "$RUNTIME_PATCH"
fi

ARENA_PATCH="${PROJECT_ROOT}/patches/isaaclab-arena-local.patch"
if [[ -f "${ARENA_PATCH}" ]]; then
    if git -C "${ARENA_ROOT}" apply --reverse --check "${ARENA_PATCH}" >/dev/null 2>&1; then
        echo "Project Arena patch already applied."
    elif git -C "${ARENA_ROOT}" apply --check "${ARENA_PATCH}"; then
        git -C "${ARENA_ROOT}" apply "${ARENA_PATCH}"
        echo "Applied project Arena patch."
    else
        echo "ERROR: Project Arena patch does not apply cleanly: ${ARENA_PATCH}" >&2
        exit 1
    fi
fi

RUNTIME_PATCH="${PROJECT_ROOT}/patches/isaaclab-arena-learner-runtime.patch"
if git -C "$ARENA_ROOT" apply --reverse --check "$RUNTIME_PATCH" >/dev/null 2>&1; then
    echo "Learner runtime patch already applied."
elif git -C "$ARENA_ROOT" apply --check "$RUNTIME_PATCH"; then
    git -C "$ARENA_ROOT" apply "$RUNTIME_PATCH"
else
    echo "ERROR: Learner runtime patch does not apply cleanly." >&2
    exit 1
fi

XR_PATCH="${PROJECT_ROOT}/patches/isaaclab-quest-xr-anchor.patch"
LAB_ROOT="${ARENA_ROOT}/submodules/IsaacLab"
if git -C "$LAB_ROOT" apply --reverse --check "$XR_PATCH" >/dev/null 2>&1; then
    echo "Quest XR anchor patch already applied."
elif git -C "$LAB_ROOT" apply --check "$XR_PATCH"; then
    git -C "$LAB_ROOT" apply "$XR_PATCH"
    echo "Applied Quest XR anchor compatibility patch."
else
    echo "ERROR: Quest XR anchor patch does not apply cleanly." >&2
    exit 1
fi

echo "Arena ref:       ${current_branch:-detached ${ARENA_REF}} @ $(git -C "${ARENA_ROOT}" rev-parse --short=12 HEAD)"
echo "Isaac Lab ref:   $(git -C "${ARENA_ROOT}/submodules/IsaacLab" rev-parse --short=12 HEAD)"
echo "Isaac GR00T ref: $(git -C "${ARENA_ROOT}/submodules/Isaac-GR00T" rev-parse --short=12 HEAD)"
echo "Dependency setup complete: ${ARENA_ROOT}"
