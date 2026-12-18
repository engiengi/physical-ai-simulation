#!/usr/bin/env python3
"""Read-only readiness report. PASS is NOT a headset/latency acceptance test."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PIN = "8b4a3a47fc53de23e8205089d71109a2e2348acd"


def command(args):
    try:
        result = subprocess.run(args, text=True, capture_output=True, timeout=30)
        return result.returncode, (result.stdout + result.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as error:
        return 1, str(error)


def inspect_host(host, container):
    checks = []

    def check(name, passed, detail):
        checks.append({"check": name, "pass": bool(passed), "detail": detail})

    check("architecture", platform.machine() == "x86_64", platform.machine())
    release = Path("/etc/os-release").read_text() if Path("/etc/os-release").exists() else ""
    check("os", 'ID=ubuntu' in release and bool(re.search(r'VERSION_ID="(?:22\.04|24\.04)"', release)), release)
    free = shutil.disk_usage(ROOT).free / 2**30
    check("recording_free_disk", free >= 10, {"free_gib": round(free, 2), "minimum_after_install_gib": 10,
                                               "fresh_install_recommended_gib": 250})
    rc, gpu = command(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
    check("nvidia_smi", rc == 0, gpu)
    if rc == 0:
        rows = [row.split(",") for row in gpu.splitlines()]
        eligible = []
        for row in rows:
            try:
                name, memory, driver = (x.strip() for x in row)
                ok = float(memory) >= 15000 and tuple(int(x) for x in driver.split(".")) >= (580, 95, 5)
                ok = ok and not re.search(r'\b(?:H100|H200|A100|B200|GB10)\b', name)
                eligible.append(bool(ok))
            except (ValueError, TypeError):
                eligible.append(False)
        check("gpu_preconditions", any(eligible), "Require supported RTX rendering/encoding GPU, 16GB+, driver580.95.05+; verify GPU against official requirements.")
    rc, arena = command(["git", "-C", str(ROOT / "external/IsaacLab-Arena"), "rev-parse", "HEAD"])
    check("arena_pin", rc == 0 and arena == PIN, arena)
    rc, raw = command(["docker", "inspect", container])
    check("docker_access", rc == 0, raw if rc else container)
    if rc == 0:
        try:
            info = json.loads(raw)[0]
            check("container_running", info["State"]["Running"], info["State"]["Status"])
            check("host_network", info["HostConfig"]["NetworkMode"] == "host", info["HostConfig"]["NetworkMode"])
            mounts = {m["Destination"]: m for m in info["Mounts"]}
            for target, local in [("/datasets", "data"), ("/eval", "outputs")]:
                mount = mounts.get(target, {})
                check("mount" + target, Path(mount.get("Source", "/missing")).resolve() == (ROOT / local).resolve()
                      and mount.get("RW", False), mount.get("Source", "missing"))
            if host == "local":
                display = [e for e in info["Config"].get("Env", []) if e.startswith("DISPLAY=")]
                check("container_display", any(e != "DISPLAY=" for e in display), display)
        except (ValueError, KeyError, IndexError) as error:
            check("container_metadata", False, str(error))
        rc, version = command(["docker", "exec", container, "/isaac-sim/python.sh", "-c",
                               'from importlib.metadata import version; print(version("isaacteleop"))'])
        check("isaacteleop_pin", rc == 0 and version.splitlines()[-1:] == ["1.1.8"], version)
        rc, result = command(["docker", "exec", container, "nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
        check("container_gpu", rc == 0, result)
    if host == "local":
        check("desktop_display", bool(os.environ.get("DISPLAY")), os.environ.get("DISPLAY", "unset"))
    return {"timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "host_profile": host,
            "container": container, "ready_for_connection_test": all(c["pass"] for c in checks),
            "headset_tested": False, "checks": checks,
            "manual_checks": ["Quest3S/controller tracking", "TLS certificate and firewall from Quest network",
                              "image/left/right/sticks/reset", "latency", "successful HDF5 and replay"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", choices=["local", "brev"], required=True)
    parser.add_argument("--container", default="isaaclab_arena-latest")
    args = parser.parse_args()
    report = inspect_host(args.host, args.container)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["ready_for_connection_test"] else 1)
