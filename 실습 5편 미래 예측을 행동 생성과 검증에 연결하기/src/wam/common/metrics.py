
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Evidence-only selection metrics. Distances never mix layouts or units implicitly."""
import itertools
import numpy as np
from scipy.spatial.transform import Rotation
from wam.common.action_utils import tau_absolute16


def candidate_diversity(candidates, layout="native", scales=None):
    a = np.asarray(candidates, dtype=np.float64)
    if a.ndim != 3 or min(a.shape) == 0 or not np.isfinite(a).all():
        raise ValueError("Candidates must be finite [N,T,D] with matching horizons")
    pairs = list(itertools.combinations(range(len(a)), 2))
    result = {"candidate_count": len(a), "pair_count": len(pairs), "layout": layout,
              "mean_pairwise_action_distance": None}
    if not pairs:
        return result
    if layout == "dual_eef_absolute_xyz_xyzw_gripper_16":
        a = np.stack([tau_absolute16(x) for x in a])
        result["xyz_rms_metres"] = float(np.mean([np.sqrt(np.mean((a[i, :, [0, 1, 2, 8, 9, 10]] - a[j, :, [0, 1, 2, 8, 9, 10]])**2)) for i, j in pairs]))
        angles = []
        for i, j in pairs:
            for start in (3, 11):
                angles.extend((Rotation.from_quat(a[i, :, start:start+4]).inv() *
                               Rotation.from_quat(a[j, :, start:start+4])).magnitude())
        result["rotation_geodesic_radians"] = float(np.mean(angles))
        result["gripper_rms_native"] = float(np.mean([np.sqrt(np.mean((a[i, :, [7, 15]] - a[j, :, [7, 15]])**2)) for i, j in pairs]))
        result["note"] = "Separate physical units; quaternion sign is not a rotation difference"
    else:
        scale = np.ones(a.shape[-1]) if scales is None else np.asarray(scales)
        if scale.shape != (a.shape[-1],) or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("Scales must be positive finite per-channel units")
        result["mean_pairwise_action_distance"] = float(np.mean([np.sqrt(np.mean(((a[i]-a[j])/scale)**2)) for i, j in pairs]))
        result["note"] = "RMS in declared channel units; not safety or cross-layout comparability"
        result["scales"] = scale.tolist()
    return result


def selection_gain(records):
    """Paired task/seed/initial-state trials; predictions cannot substitute for success."""
    seen, differences = set(), []
    for row in records:
        if row.get("synthetic"):
            raise ValueError("Synthetic records are not measured selection evidence")
        key = tuple(row.get(k) for k in ("task", "seed", "initial_state_id"))
        if any(v is None for v in key) or key in seen:
            raise ValueError("Require unique paired task/seed/initial_state_id")
        seen.add(key)
        for k in ("baseline_success", "selected_success"):
            if not isinstance(row.get(k), bool):
                raise ValueError("Both outcomes must be measured booleans, not progress scores")
        if not row.get("baseline_evidence") or not row.get("selected_evidence"):
            raise ValueError("Require evidence paths for both rollouts")
        differences.append(int(row["selected_success"]) - int(row["baseline_success"]))
    n = len(records)
    return {"paired_trials": n, "selection_gain": float(np.mean(differences)) if n else None,
            "baseline_success_rate": sum(r["baseline_success"] for r in records) / n if n else None,
            "selected_success_rate": sum(r["selected_success"] for r in records) / n if n else None,
            "semantics": "measured selected success rate minus baseline, matched initial conditions"}
