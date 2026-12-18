
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Official Tau server with per-inference GPU/latency records, without upstream edits."""
import argparse
import os
import runpy
import sys
import time
from pathlib import Path

ROOT = _wam_root
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["vam", "simulator"], required=True)
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0,
                   help="Reset RNG before each independent observation/candidate for controlled comparisons")
    a, rest = p.parse_known_args()
    a.artifacts = a.artifacts.resolve()
    repo = ROOT / "external/tau0"
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    import torch
    from wam.common.io import environment, write_json
    if a.mode == "vam":
        from web_infer_utils.TauPolicy import TauPolicy as Model
        module = "web_infer_utils.server"
    else:
        from web_infer_utils.simulator.TauSimulator import TauSimulator as Model
        module = "web_infer_utils.simulator.server_sim"
    write_json(a.artifacts / "environment.json", environment())
    original = Model.play

    def recorded(self, *args, **kwargs):
        import random
        import numpy as np
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        torch.cuda.manual_seed_all(a.seed)
        target = a.artifacts
        if kwargs.get("video_save_folder"):
            target = Path(kwargs["video_save_folder"])
        elif kwargs.get("save_sim_video") and kwargs.get("sim_path"):
            target = Path(kwargs["sim_path"]).parent
        if not (target / "server_environment.json").exists():
            write_json(target / "server_environment.json", environment())
        torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        try:
            return original(self, *args, **kwargs)
        finally:
            torch.cuda.synchronize(self.device)
            write_json(target / f"inference_{time.time_ns()}.json", {
                "seed": a.seed, "rng_reset_per_request": True,
                "bitwise_determinism_guaranteed": False,
                "latency_seconds": time.perf_counter() - started,
                "torch_cuda_version": torch.version.cuda, "dtype": str(self.dtype),
                "peak_memory_mb": torch.cuda.max_memory_allocated(self.device) / 1024**2,
                "reserved_memory_mb": torch.cuda.max_memory_reserved(self.device) / 1024**2})
    Model.play = recorded
    sys.argv = [module, *rest]
    runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
