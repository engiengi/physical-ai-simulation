
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Fill official taco TTC config paths, never substitute dual-arm pretrained weights."""
import argparse
import sys
from pathlib import Path
import yaml

ROOT = _wam_root
sys.path.insert(0, str(ROOT))
from wam.common.ttc import validate_ttc_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vam", type=Path, required=True, help="post-trained taco VAM checkpoint, NOT pretrained dual-arm")
    p.add_argument("--simulator", type=Path, required=True, help="matching post-trained taco Simulator")
    p.add_argument("--wan", type=Path, default=ROOT / "checkpoints/Wan2.2-TI2V-5B")
    p.add_argument("--output", type=Path, default=ROOT / "configs/generated/tau0_ttc.yaml")
    a = p.parse_args()
    repo = ROOT / "external/tau0"
    cfg = yaml.safe_load((repo / "configs/deployment/tau_posttrain_taco_play_abs_ttc.yaml").read_text())
    cfg["diffusion_model"]["model_path"] = str(a.vam.resolve())
    cfg["sim_diffusion_model"]["model_path"] = str(a.simulator.resolve())
    for key in ("statistics_file", "sim_statistics_file"):
        cfg[key] = str((repo / cfg[key]).resolve())
    cfg["vae_path"] = str((a.wan / "Wan2.2_VAE.pth").resolve())
    cfg["text_encoder"]["checkpoint_path"] = str((a.wan / "models_t5_umt5-xxl-enc-bf16.pth").resolve())
    cfg["text_encoder"]["tokenizer_path"] = str((a.wan / "google/umt5-xxl").resolve())
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    validate_ttc_config(a.output, require_assets=False)
    print(f"{a.output}; paths configured only, model assets are validated by src/wam/workflows/run_tau0_ttc.py --execute")

if __name__ == "__main__":
    main()
