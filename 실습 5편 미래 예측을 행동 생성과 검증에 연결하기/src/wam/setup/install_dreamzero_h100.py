
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Install the pinned DreamZero Hopper inference environment (no GB200 TensorRT).

Run with Python 3.11 in a fresh virtualenv. Upstream files remain unchanged.
Dependency list is taken from the pinned official pyproject, except optional
TensorRT/ModelOpt acceleration packages which the Hopper path does not use.
"""
import argparse
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = _wam_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("Use Python 3.11 in a fresh environment")
    repo = ROOT / "external/dreamzero"
    dependencies = tomllib.loads((repo / "pyproject.toml").read_text())["project"]["dependencies"]
    omitted = {"tensorrt", "nvidia-modelopt", "nvidia-modelopt-core"}
    dependencies = [d for d in dependencies if re.split(r"[=<>!;\[]", d)[0].strip() not in omitted]
    # 0.19.6 circularly imports OPT while official Transformers 4.51.3 loads.
    dependencies = ["deepspeed==0.17.6" if d == "deepspeed" else d for d in dependencies]
    commands = [
        [sys.executable, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel", "packaging", "ninja"],
        [sys.executable, "-m", "pip", "install", "torch==2.8.0", "torchvision==0.23.0", "torchaudio==2.8.0", "--index-url", "https://download.pytorch.org/whl/cu129"],
        [sys.executable, "-m", "pip", "install", *dependencies],
        [sys.executable, "-m", "pip", "install", "--no-deps", "-e", str(repo)],
        # Official release wheel avoids setup.py cross-filesystem rename failures
        # when the large pip cache lives on the cloud's separate data disk.
        [sys.executable, "-m", "pip", "install", "--no-deps",
         "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"],
    ]
    for command in commands:
        print(command, flush=True)
        if args.execute:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
