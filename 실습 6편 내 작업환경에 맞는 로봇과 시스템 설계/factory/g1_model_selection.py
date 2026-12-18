"""Select the released factory policy or the public Arena G1 comparison policy."""
from pathlib import Path
import json


def resolve_checkpoint(root: Path, profile: str = "adapted", checkpoint: str | None = None) -> Path:
    if checkpoint:
        selected = Path(checkpoint).expanduser().resolve()
    elif profile == "adapted":
        selected = (root / "models/groot_factory_checkpoint1500").resolve()
    elif profile == "official":
        selected = Path("/models/isaaclab_arena/locomanipulation_tutorial/checkpoint-20000")
    else:
        raise ValueError(f"Unknown GR00T profile: {profile}")
    required = ["config.json", "processor_config.json", "statistics.json", "embodiment_id.json"]
    missing = [name for name in required if not (selected / name).is_file()]
    if not list(selected.glob("*.safetensors")):
        missing.append("*.safetensors")
    if missing:
        raise FileNotFoundError(
            f"GR00T {profile} checkpoint incomplete: {selected}; missing {', '.join(missing)}. "
            "Restore the course checkpoint first, or explicitly select --model-profile official."
        )
    return selected


def verify_release_identity(root: Path, weights: dict[str, str]) -> None:
    """Fail before inference if the default factory release is not restored."""
    expected=json.loads((root/'configs/groot_factory_release.json').read_text())['weights_sha256']
    if weights != expected:
        raise ValueError('Factory checkpoint-1500 identity mismatch. Restore the released model; '
                         'use --checkpoint explicitly for an intentional custom model.')
