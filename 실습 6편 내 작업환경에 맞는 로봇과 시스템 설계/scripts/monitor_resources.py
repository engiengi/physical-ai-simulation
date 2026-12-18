"""Sample GB10 GPU activity and host unified-memory availability until STOP exists."""
import argparse
import json
import subprocess
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--output", required=True)
p.add_argument("--stop-file", required=True)
args = p.parse_args()
with Path(args.output).open("w", buffering=1) as f:
    while not Path(args.stop_file).exists():
        memory = {line.split(":")[0]: line.split(":")[1].strip() for line in Path("/proc/meminfo").read_text().splitlines()}
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,temperature.gpu,memory.used",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
            row = {"wall_time_unix": time.time(), "gpu_util_power_temp_mem": gpu.stdout.strip(),
                   "gpu_stderr": gpu.stderr.strip(), "mem_available": memory["MemAvailable"],
                   "mem_total": memory["MemTotal"]}
            f.write(json.dumps(row) + "\n")
        except subprocess.TimeoutExpired:
            f.write(json.dumps({"wall_time_unix": time.time(), "error": "nvidia-smi timeout"}) + "\n")
        time.sleep(1)
