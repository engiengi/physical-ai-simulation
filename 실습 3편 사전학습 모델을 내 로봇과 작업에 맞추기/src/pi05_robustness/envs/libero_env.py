from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from pi05_robustness.positions import PositionSet, Workspace, cyclic_permute, validate_layout


def resolve_task(suite_name: str, query: str | None = None, task_id: int | None = None):
    from libero.libero import benchmark

    suites = benchmark.get_benchmark_dict()
    if suite_name not in suites:
        raise ValueError(f"Unknown suite {suite_name!r}; choices: {sorted(suites)}")
    suite = suites[suite_name]()
    if task_id is not None:
        return suite, int(task_id)
    # LIBERO-plus replaces each original suite with thousands of perturbation
    # entries, while retaining the canonical BDDL/init files on disk. Prefer
    # that exact canonical task for a natural-language query so "Standard"
    # does not silently resolve to the first `_table_1` variant.
    canonical_name = re.sub(r"[^a-z0-9]+", "_", (query or "").lower()).strip("_")
    canonical_bddl = Path(benchmark.get_libero_path("bddl_files")) / suite_name / f"{canonical_name}.bddl"
    canonical_init = (
        Path(benchmark.get_libero_path("init_states")) / suite_name / f"{canonical_name}.pruned_init"
    )
    if canonical_name and canonical_bddl.is_file() and canonical_init.is_file():
        suite.tasks = [
            benchmark.Task(
                name=canonical_name,
                language=query,
                problem="Libero",
                problem_folder=suite_name,
                bddl_file=canonical_bddl.name,
                init_states_file=canonical_init.name,
            )
        ]
        suite.n_tasks = 1
        return suite, 0
    normalized = (query or "").lower().replace("put it", "place it")
    matches = []
    for index in range(suite.n_tasks):
        task = suite.get_task(index)
        language = task.language.lower().replace("put it", "place it")
        if normalized in language or language in normalized:
            matches.append(index)
    if not matches:
        descriptions = [suite.get_task(i).language for i in range(suite.n_tasks)]
        raise ValueError(f"No task matching {query!r} in {suite_name}: {descriptions}")
    return suite, matches[0]


class PositionedLiberoEnv:
    """Thin wrapper around LeRobot v0.6.0's verified LIBERO adapter.

    Position changes operate on MuJoCo free-joint qpos after the canonical
    LIBERO init state is restored. The resulting full simulator state can be
    saved and replayed exactly across controlled evaluation variants.
    """

    def __init__(self, env: Any, workspace: Workspace | None = None, settle_steps: int = 15):
        self.env = env
        self.workspace = workspace
        self.settle_steps = settle_steps
        self.last_layout: dict[str, Any] = {}

    @property
    def task_description(self) -> str:
        return self.env.task_description

    def _control_env(self):
        self.env._ensure_env()
        return self.env._env

    def reset(
        self,
        *,
        seed: int,
        position: PositionSet | None = None,
        state: np.ndarray | None = None,
    ):
        init_states = getattr(self.env, "_init_states", None)
        init_state_id = int(getattr(self.env, "init_state_id", 0))
        official_init_state_index = (
            init_state_id % len(init_states) if init_states is not None and len(init_states) else None
        )
        observation, info = self.env.reset(seed=seed)
        control = self._control_env()
        if state is not None:
            raw = control.set_init_state(np.asarray(state))
            observation = self.env._format_raw_obs(raw)
        elif position is not None:
            self._apply_position(position)
            raw = control.regenerate_obs_from_state(control.get_sim_state())
            observation = self.env._format_raw_obs(raw)
        else:
            self.last_layout = self._layout_snapshot("standard")
        info["state"] = control.get_sim_state().copy()
        info["layout"] = self.last_layout.copy()
        info["official_init_state_index"] = official_init_state_index
        return observation, info

    def _layout_snapshot(self, position_id: str) -> dict[str, Any]:
        control = self._control_env()
        records = self._movable_joint_records()
        interest = list(control.obj_of_interest)
        target_index = next((i for i, row in enumerate(records) if row[0] == interest[0]), 0)
        distractor_indices = [i for i, row in enumerate(records) if row[0] not in set(interest)]
        qpos = control.sim.data.qpos
        return {
            "position_id": position_id,
            "target": records[target_index][0],
            "target_xy": qpos[records[target_index][2] : records[target_index][2] + 2].tolist(),
            "distractor_order": [records[index][0] for index in distractor_indices],
            "distractors": {
                records[index][0]: qpos[records[index][2] : records[index][2] + 2].tolist()
                for index in distractor_indices
            },
        }

    def _movable_joint_records(self) -> list[tuple[str, str, int]]:
        control = self._control_env()
        model = control.sim.model
        records = []
        for obj in control.env.objects:
            for joint_name in getattr(obj, "joints", []):
                joint_id = model.joint_name2id(joint_name)
                # MuJoCo/robosuite free joint type is 0 and qpos is xyz + quaternion.
                if int(model.jnt_type[joint_id]) == 0:
                    records.append((obj.name, joint_name, int(model.jnt_qposadr[joint_id])))
        return records

    def _apply_position(self, position: PositionSet) -> None:
        control = self._control_env()
        records = self._movable_joint_records()
        if len(records) < 2:
            raise RuntimeError("Task exposes fewer than two movable object free joints")
        interest = list(control.obj_of_interest)
        target_index = next((i for i, row in enumerate(records) if row[0] == interest[0]), 0)
        excluded = {name for name in interest}
        distractor_indices = [i for i, row in enumerate(records) if row[0] not in excluded]
        qpos = control.sim.data.qpos
        original = np.asarray([qpos[address : address + 2].copy() for _, _, address in records])
        target_xy = original[target_index] + np.asarray(position.target_xy)
        distractor_xy = cyclic_permute(original[distractor_indices], position.permutation)
        if self.workspace is not None:
            reasons = validate_layout(target_xy, distractor_xy, self.workspace)
            if reasons:
                raise ValueError(f"Rejected position {position.id}: {', '.join(reasons)}")
        qpos[records[target_index][2] : records[target_index][2] + 2] = target_xy
        for index, xy in zip(distractor_indices, distractor_xy, strict=True):
            qpos[records[index][2] : records[index][2] + 2] = xy
        control.sim.forward()
        for _ in range(self.settle_steps):
            control.step(np.asarray([0, 0, 0, 0, 0, 0, -1], dtype=np.float32))
        control.sim.forward()
        # Reject physical interpenetration after placement. Existing robot/table
        # contacts are ignored; moved-target/distractor contacts with any task
        # object (including the receptacle) are rejected.
        moved_names = {records[target_index][0], *(records[i][0] for i in distractor_indices)}
        model, data = control.sim.model, control.sim.data
        object_root_bodies = {
            obj.name: getattr(obj, "root_body", obj.name)
            for obj in control.env.objects
            if obj.name in {record[0] for record in records}
        }
        root_owner = {
            model.body_name2id(body_name): object_name
            for object_name, body_name in object_root_bodies.items()
        }

        def object_owner(body_id: int) -> str | None:
            while body_id > 0:
                if body_id in root_owner:
                    return root_owner[body_id]
                body_id = int(model.body_parentid[body_id])
            return None

        bad_contacts = []
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            object1 = object_owner(int(model.geom_bodyid[contact.geom1]))
            object2 = object_owner(int(model.geom_bodyid[contact.geom2]))
            if (
                object1
                and object2
                and object1 != object2
                and (object1 in moved_names or object2 in moved_names)
            ):
                bad_contacts.append(f"{object1}:{object2}")
        if bad_contacts:
            raise ValueError(f"Rejected position {position.id}: MuJoCo collision {sorted(set(bad_contacts))}")
        self.last_layout = self._layout_snapshot(position.id)

    def step(self, action: np.ndarray):
        # LeRobot's LiberoEnv.step() resets the simulator immediately after a
        # terminal transition. That is convenient for generic Gym rollouts,
        # but it makes post-step object poses refer to the next reset while the
        # returned pixels/robot state still refer to the terminal transition.
        # Keep the simulator at the terminal state; callers explicitly reset
        # between episodes.
        self.env._ensure_env()
        raw_action = np.asarray(action, dtype=np.float32)
        if raw_action.ndim != 1:
            raise ValueError(f"Expected a 1-D action, got {raw_action.shape}")
        raw_obs, reward, done, info = self.env._env.step(raw_action)
        is_success = bool(self.env._env.check_success())
        terminated = bool(done or is_success)
        info.update(
            {
                "task": self.env.task,
                "task_id": self.env.task_id,
                "done": bool(done),
                "is_success": is_success,
            }
        )
        observation = self.env._format_raw_obs(raw_obs)
        return observation, reward, terminated, False, info

    def render_viewer(self) -> int:
        control = self._control_env()
        render = getattr(control.env, "render", None)
        viewer = getattr(control.env, "viewer", None)
        captured = []
        previous = getattr(viewer, "keypress_callback", None)
        def capture(key):
            if key >= 0:
                captured.append(key)
            if previous is not None:
                previous(key)
        # robosuite's OpenCV viewer polls keys while rendering. Preserve that
        # input for the interactive loop instead of silently consuming it.
        supports_callback = callable(getattr(viewer, "add_keypress_callback", None))
        if supports_callback:
            viewer.add_keypress_callback(capture)
        try:
            if render is not None:
                render()
        finally:
            if supports_callback:
                viewer.add_keypress_callback(previous)
        return captured[-1] if captured else -1

    def camera_planar_axes(self, camera_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Return displayed screen-right/up directions projected onto robot XY."""
        control = self._control_env()
        model, data = control.sim.model, control.sim.data
        camera_id = model.camera_name2id(camera_name)
        rotation = np.asarray(data.cam_xmat[camera_id]).reshape(3, 3)
        # The project display reverses both image axes to match LIBERO's raw
        # camera convention, so displayed right/up are negative local X/Y.
        right = -rotation[:, 0][:2]
        up = -rotation[:, 1][:2]

        def normalized(vector: np.ndarray, fallback: np.ndarray) -> np.ndarray:
            norm = float(np.linalg.norm(vector))
            return vector / norm if norm > 1e-6 else fallback

        right = normalized(right, np.asarray([0.0, -1.0]))
        # Make the projected directions stable and perpendicular even when the
        # wrist camera is steeply pitched toward the table.
        up = up - np.dot(up, right) * right
        up = normalized(up, np.asarray([-right[1], right[0]]))
        return right.astype(np.float32), up.astype(np.float32)

    def project_world_point(
        self,
        point: np.ndarray,
        camera_name: str,
        width: int,
        height: int,
    ) -> tuple[float, float] | None:
        """Project a MuJoCo world point into the displayed camera image."""
        control = self._control_env()
        model, data = control.sim.model, control.sim.data
        camera_id = model.camera_name2id(camera_name)
        rotation = np.asarray(data.cam_xmat[camera_id]).reshape(3, 3)
        camera_point = rotation.T @ (
            np.asarray(point, dtype=float) - np.asarray(data.cam_xpos[camera_id])
        )
        depth = -float(camera_point[2])
        if depth <= 1e-6:
            return None
        half_fovy = np.deg2rad(float(model.cam_fovy[camera_id])) / 2.0
        tangent = float(np.tan(half_fovy))
        aspect = float(width) / float(height)
        normalized_x = float(camera_point[0]) / (depth * tangent * aspect)
        normalized_y = float(camera_point[1]) / (depth * tangent)
        # The camera view applies [::-1, ::-1] to LIBERO's raw OpenGL
        # image. OpenGL's bottom-origin accounts for the vertical conversion;
        # the additional horizontal reversal changes the X sign here.
        pixel_x = (1.0 - normalized_x) * 0.5 * width
        pixel_y = (1.0 - normalized_y) * 0.5 * height
        if not (0 <= pixel_x < width and 0 <= pixel_y < height):
            return None
        return pixel_x, pixel_y

    def close(self) -> None:
        self.env.close()


def make_env(
    suite_name: str,
    query: str | None,
    task_id: int | None,
    *,
    image_size: int = 256,
    episode_length: int | None = None,
    control_mode: str = "relative",
    workspace: Workspace | None = None,
    viewer: bool = False,
    settle_steps: int = 15,
) -> PositionedLiberoEnv:
    from lerobot.envs.libero import LiberoEnv

    suite, resolved_task_id = resolve_task(suite_name, query, task_id)
    env = LiberoEnv(
        task_suite=suite,
        task_id=resolved_task_id,
        task_suite_name=suite_name,
        observation_width=image_size,
        observation_height=image_size,
        obs_type="pixels_agent_pos",
        episode_length=episode_length,
        control_mode=control_mode,
        is_libero_plus=True,
    )
    if viewer:
        # LeRobot intentionally uses OffScreenRenderEnv. Interactive rollout
        # needs robosuite's actual GLFW viewer as well as both camera streams.
        from libero.libero.envs.env_wrapper import ControlEnv

        def ensure_interactive_env():
            if env._env is not None:
                return
            control = ControlEnv(
                bddl_file_name=env._task_bddl_file,
                camera_heights=image_size,
                camera_widths=image_size,
                has_renderer=True,
                has_offscreen_renderer=True,
                render_camera="agentview",
            )
            control.reset()
            env._env = control

        env._ensure_env = ensure_interactive_env
    return PositionedLiberoEnv(env, workspace, settle_steps=settle_steps)


def save_state_manifest(path: str | Path, records: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    serializable = []
    for i, record in enumerate(records):
        key = f"state_{i:05d}"
        arrays[key] = np.asarray(record["state"])
        serializable.append({k: v for k, v in record.items() if k != "state"} | {"state_key": key})
    np.savez_compressed(path.with_suffix(".npz"), **arrays)
    path.with_suffix(".json").write_text(json.dumps(serializable, indent=2), encoding="utf-8")


def load_state_manifest(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    arrays = np.load(path.with_suffix(".npz"))
    return [record | {"state": arrays[record["state_key"]]} for record in metadata]
