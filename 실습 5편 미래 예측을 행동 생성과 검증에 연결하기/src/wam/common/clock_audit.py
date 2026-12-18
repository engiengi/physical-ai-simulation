"""Explicit clock provenance for matching remote predictions to rollouts."""
import subprocess
import time


def audit_clock(host, *, now=time.time_ns, run=subprocess.check_output):
    if host == "local":
        value = now()
        return {"source": "same_host", "remote_time_ns": value,
                "local_before_ns": value, "local_after_ns": value,
                "offset_midpoint_seconds": 0.0, "uncertainty_seconds": 0.0}
    if not host or host.startswith("-") or any(c.isspace() for c in host):
        raise ValueError("Use 'local' or an explicit SSH host alias")
    before = now()
    remote = int(run(["ssh", "-o", "BatchMode=yes", "-o", "ForwardAgent=no",
                      host, "date +%s%N"], text=True, timeout=15))
    after = now()
    record = {"source": "ssh", "host": host, "remote_time_ns": remote,
              "local_before_ns": before, "local_after_ns": after,
              "offset_midpoint_seconds": (remote - (before + after) / 2) / 1e9,
              "uncertainty_seconds": (after - before) / 2e9}
    return record


def clock_is_usable(record, tolerance_seconds=1.0):
    return abs(record["offset_midpoint_seconds"]) + record["uncertainty_seconds"] <= tolerance_seconds
