
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Create machine-local deployment YAMLs; never edit official files in place."""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(_wam_root))
from wam.common.io import ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/tau-0-wm")
    p.add_argument("--wan", type=Path, default=ROOT / "checkpoints/Wan2.2-TI2V-5B")
    a = p.parse_args()
    repo = ROOT / "external/tau0"
    output = ROOT / "configs/generated"
    output.mkdir(parents=True, exist_ok=True)
    for model, src, sub in (("tau0_vam", "tau_pretrain_rela_eef6d.yaml", ""), ("tau0_simulator", "tau_simulator.yaml", "simulator")):
        cfg = yaml.safe_load((repo / "configs/deployment" / src).read_text())
        weights = a.checkpoint / sub
        # The released Simulator is one .bin file, whereas the VAM has a
        # sharded index. Upstream interprets every directory as sharded.
        if (weights / "diffusion_pytorch_model.bin").is_file():
            weights = weights / "diffusion_pytorch_model.bin"
        cfg["diffusion_model"]["model_path"] = str(weights.resolve())
        cfg["vae_path"] = str((a.wan / "Wan2.2_VAE.pth").resolve())
        cfg["text_encoder"]["checkpoint_path"] = str((a.wan / "models_t5_umt5-xxl-enc-bf16.pth").resolve())
        cfg["text_encoder"]["tokenizer_path"] = str((a.wan / "google/umt5-xxl").resolve())
        cfg["statistics_file"] = str((repo / cfg["statistics_file"]).resolve())
        target = output / f"{model}.yaml"
        target.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print(target)


if __name__ == "__main__":
    main()
