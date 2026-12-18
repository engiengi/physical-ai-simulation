"""Bounded G1 Mimic settings for the pinned Arena source; source files stay intact."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys

arena = Path("/workspaces/isaaclab_arena")
sys.path.insert(0, str(arena))
seed = int(os.environ.get("MIMIC_SEED", "42"))
radius = float(os.environ.get("MIMIC_XY_RANGE", "0.025"))
if not 0 <= seed < 2**31 or not math.isfinite(radius) or not 0 <= radius <= 0.025:
    raise ValueError("MIMIC_SEED: 0..2147483647; MIMIC_XY_RANGE: 0..0.025 metres")
from isaaclab_arena_environments.galileo_g1_locomanip_pick_and_place_environment import GalileoG1LocomanipPickAndPlaceEnvironment
import inspect
import textwrap
module = sys.modules[GalileoG1LocomanipPickAndPlaceEnvironment.__module__]
source = textwrap.dedent(inspect.getsource(GalileoG1LocomanipPickAndPlaceEnvironment.get_env))
old = "XY_RANGE_M = 0.025"
if source.count(old) != 1: raise RuntimeError("Arena version changed: review the G1 starting-position adapter")
namespace = dict(vars(module))
exec(compile("from __future__ import annotations\n" + source.replace(old, f"XY_RANGE_M = {radius!r}"), str(arena / "student_mimic_pose"), "exec"), namespace)
GalileoG1LocomanipPickAndPlaceEnvironment.get_env = namespace["get_env"]
script = arena / "isaaclab_arena/scripts/imitation_learning/generate_dataset.py"
source = script.read_text()
old = "    env_cfg.env_name = env_name"
if source.count(old) != 1: raise RuntimeError("Arena version changed: review the Mimic seed adapter")
source = source.replace(old, old + f"\n    env_cfg.seed = {seed}\n    env_cfg.datagen_config.seed = {seed}")
output = Path(sys.argv[sys.argv.index("--output_file") + 1])
output.parent.mkdir(parents=True, exist_ok=True)
with output.with_suffix(".plan.json").open("x") as f:
    json.dump(dict(seed=seed, xy_range_m=radius, argv=sys.argv[1:],
                   source_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
                   purpose="teacher-generated demonstrations, not human teleoperation"), f, indent=2)
exec(compile(source, str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})
