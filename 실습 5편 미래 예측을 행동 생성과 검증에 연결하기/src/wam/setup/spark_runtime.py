
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Reuse a proven ARM64 Torch wheel read-only; new environment overrides other dependencies."""
import argparse
import subprocess
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--env", type=Path, required=True)
p.add_argument("--torch-base", type=Path, required=True)
a = p.parse_args()
py = a.env / "bin/python"
target_version = subprocess.check_output([str(py), "-c", "import sys; print(sys.version_info[:2])"], text=True).strip()
base_version = subprocess.check_output([str(a.torch_base / "bin/python"), "-c", "import sys; print(sys.version_info[:2])"], text=True).strip()
if target_version != base_version:
    raise SystemExit(f"Python ABI mismatch: target={target_version}, Torch base={base_version}; create the venv with the base interpreter")
base = next((a.torch_base / "lib").glob("python*/site-packages"))
target = next((a.env / "lib").glob("python*/site-packages"))
if not (base / "torch").is_dir():
    raise SystemExit("Expected existing CUDA Torch installation")
(target / "spark_torch_base.pth").write_text(str(base.resolve()) + "\n")
subprocess.run([str(py), "-c", "import torch; print(torch.__version__,torch.version.cuda,torch.cuda.is_available())"], check=True)
