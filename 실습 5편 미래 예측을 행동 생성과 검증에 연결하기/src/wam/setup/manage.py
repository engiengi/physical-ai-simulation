
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Reproducible upstream/environment installer. Inspect plan first; --execute runs it."""
import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = _wam_root
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["dreamzero", "tau0", "openwam"])
    p.add_argument("--execute", action="store_true")
    p.add_argument("--clone-only", action="store_true")
    p.add_argument("--env-name", help="Default: env_MODEL; existing environments are preserved")
    p.add_argument("--python-version", help="Exact Python version for a new environment")
    a = p.parse_args()
    # Bootstrap must work before third-party dependencies (including NumPy) exist.
    lock = json.loads((ROOT / "configs/locks/upstream.lock.json").read_text())[a.model]
    repo = ROOT / "external" / a.model
    def command(args, cwd=ROOT):
        print(f"[{cwd}] {shlex.join(map(str, args))}", flush=True)
        if a.execute:
            subprocess.run(list(map(str, args)), cwd=cwd, check=True)
    if repo.exists():
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        if head != lock["commit"]:
            raise RuntimeError(f"Existing {repo} is {head}, expected {lock['commit']}; preserve it and use the pinned checkout")
    else:
        command(["git", "clone", "--no-checkout", lock["url"], repo])
        command(["git", "checkout", "--detach", lock["commit"]], repo)
    if a.clone_only:
        return
    env = a.env_name or f"env_{a.model}"
    if a.execute:
        existing = json.loads(subprocess.check_output(["conda", "env", "list", "--json"], text=True))["envs"]
        if any(Path(path).name == env for path in existing):
            raise RuntimeError(f"Environment {env} already exists and was not modified. Use a new --env-name or reuse it manually.")
    py = a.python_version or ("3.10" if a.model == "openwam" else "3.11")
    command(["conda", "create", "-y", "-n", env, f"python={py}", "pip"])
    pip = ["conda", "run", "-n", env, "python", "-m", "pip"]
    if a.model == "dreamzero":
        command(pip + ["install", "-e", str(repo), "--extra-index-url", "https://download.pytorch.org/whl/cu129"])
        command(pip + ["install", "--no-build-isolation", "flash-attn"])
    elif a.model == "tau0":
        command(pip + ["install", "-r", repo / "requirements.txt"])
    else:
        command(pip + ["install", "torch==2.7.1", "torchvision==0.22.1", "torchaudio==2.7.1", "--index-url", "https://download.pytorch.org/whl/cu128"])
        command(pip + ["install", "-e", str(repo)])
    # Client dependencies remain in .venv_lab to avoid changing upstream pins.


if __name__ == "__main__":
    main()
