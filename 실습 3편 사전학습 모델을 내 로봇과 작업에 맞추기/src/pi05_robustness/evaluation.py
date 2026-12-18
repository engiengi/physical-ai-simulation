from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from pi05_robustness.envs.libero_env import load_state_manifest, make_env, save_state_manifest
from pi05_robustness.metrics import EpisodeMetrics, write_metrics
from pi05_robustness.positions import parse_position_sets, parse_workspace
from pi05_robustness.run_logging import RunLogger
from pi05_robustness.video import VideoWriter, tiled_views


def select_first_approached_object(
    current: str, distances: dict[str, float], threshold: float = 0.10
) -> str:
    if current or not distances:
        return current
    nearest = min(distances, key=distances.get)
    return nearest if distances[nearest] < threshold else ""


class StageTracker:
    def __init__(self, positioned_env):
        control = positioned_env._control_env()
        self.control = control
        self.target = list(control.obj_of_interest)[0]
        self.target_model = next((obj for obj in control.env.objects if obj.name == self.target), None)
        receptacles = set(list(control.obj_of_interest)[1:])
        self.objects = {
            obj.name: getattr(obj, "root_body", obj.name)
            for obj in control.env.objects
            if obj.name not in receptacles
        }
        self.initial_z = self._target_position()[2]
        self.first_selected_object = ""
        self.grasped = False
        self.dropped = False
        self.min_target_distance = float("inf")

    def _has_gripper_contact(self) -> bool | None:
        check_grasp = getattr(self.control.env, "_check_grasp", None)
        contact_geoms = getattr(self.target_model, "contact_geoms", None)
        robots = getattr(self.control.env, "robots", [])
        if check_grasp is None or contact_geoms is None or not robots:
            return None
        try:
            return bool(check_grasp(robots[0].gripper, contact_geoms))
        except (AttributeError, TypeError, ValueError):
            return None

    def _object_position(self, name: str) -> np.ndarray:
        model, data = self.control.sim.model, self.control.sim.data
        body_name = self.objects.get(name, name)
        return data.body_xpos[model.body_name2id(body_name)].copy()

    def _target_position(self) -> np.ndarray:
        return self._object_position(self.target)

    @property
    def selected(self) -> bool:
        return self.first_selected_object == self.target

    @property
    def wrong_object_selected(self) -> bool:
        return bool(self.first_selected_object and self.first_selected_object != self.target)

    @property
    def aligned(self) -> bool:
        return self.selected and self.min_target_distance < 0.055

    @property
    def target_position(self) -> np.ndarray:
        return self._target_position()

    def update(self, observation: dict) -> None:
        target = self._target_position()
        eef = np.asarray(observation["robot_state"]["eef"]["pos"])
        distances = {
            name: float(np.linalg.norm(self._object_position(name) - eef)) for name in self.objects
        }
        self.min_target_distance = min(
            self.min_target_distance, distances.get(self.target, float("inf"))
        )
        self.first_selected_object = select_first_approached_object(
            self.first_selected_object, distances
        )
        near = distances.get(self.target, float("inf")) < 0.10
        lifted = target[2] > self.initial_z + 0.025
        contact = self._has_gripper_contact()
        if lifted and (contact if contact is not None else near):
            self.grasped = True
        if self.grasped and target[2] < self.initial_z + 0.015:
            self.dropped = True


def _position_for(condition: str, position_config: dict, index: int):
    if condition == "standard":
        return None, "standard"
    _, sets = parse_position_sets(position_config, condition)
    position = sets[index % len(sets)]
    return position, position.id


def _position_variant(position, retry: int):
    """Deterministically move a rejected offset while preserving its location id."""
    if retry == 0:
        return position
    angles = (-15, 15, -30, 30, -45, 45, -60, 60, 90, 180)
    scales = (1.0, 0.8, 1.2, 0.65, 1.35)
    variant = retry - 1
    angle = math.radians(angles[variant % len(angles)])
    scale = scales[(variant // len(angles)) % len(scales)]
    x, y = position.target_xy
    return type(position)(
        id=position.id,
        target_xy=(
            scale * (x * math.cos(angle) - y * math.sin(angle)),
            scale * (x * math.sin(angle) + y * math.cos(angle)),
        ),
        permutation=position.permutation,
    )


def classify_failure(tracker: StageTracker, success: bool) -> str:
    if success:
        return ""
    if tracker.wrong_object_selected:
        return "wrong_object_selected"
    if not tracker.selected:
        return "target_not_selected"
    if not tracker.aligned:
        return "approach_alignment_failed"
    if not tracker.grasped:
        return "grasp_failed"
    if tracker.dropped:
        return "object_dropped"
    return "placement_failed"


def build_state_manifest(
    config: dict,
    position_config: dict,
    condition: str,
    episodes: int,
    output: Path,
    logger: RunLogger | None = None,
    allow_position_variants: bool = True,
):
    workspace = parse_workspace(position_config)
    env = make_env(
        config["suite"],
        config.get("task_query"),
        config.get("task_id"),
        image_size=config["image_size"],
        episode_length=config["episode_length"],
        control_mode=config["control_mode"],
        workspace=workspace,
        settle_steps=config.get("settle_steps", 15),
    )
    records = []
    try:
        for episode in range(episodes):
            position, position_id = _position_for(condition, position_config, episode)
            errors = []
            candidates = [position]
            reserve_key = f"{condition}_reserve"
            if position is not None and not allow_position_variants and reserve_key in position_config:
                _, reserve_positions = parse_position_sets(position_config, reserve_key)
                candidates.extend(reserve_positions)
            selected_position = position
            accepted = False
            for candidate_index, candidate in enumerate(candidates):
                for retry in range(50):
                    seed = int(config["seed"]) + episode * 1000 + candidate_index * 100 + retry
                    try:
                        applied_position = candidate
                        if candidate is not None and allow_position_variants:
                            applied_position = _position_variant(candidate, retry)
                        _, info = env.reset(seed=seed, position=applied_position)
                        selected_position = applied_position
                        accepted = True
                        break
                    except ValueError as error:
                        errors.append(str(error))
                        if logger is not None:
                            logger.event(
                                "state_rejected",
                                condition=condition,
                                episode=episode,
                                position_id=candidate.id if candidate is not None else position_id,
                                seed=seed,
                                reason=str(error),
                            )
                if accepted:
                    break
            if not accepted:
                raise RuntimeError(
                    f"Could not sample a valid state for {condition}/{position_id}: {errors[-5:]}"
                )
            effective_position_id = position_id
            if position is not None and selected_position is not None and selected_position.id != position.id:
                effective_position_id = f"{position_id}_replacement_{selected_position.id}"
            elif position is not None and retry and not allow_position_variants:
                effective_position_id = f"{position_id}_regen_{retry:02d}"
            records.append(
                {
                    "condition": condition,
                    "episode": episode,
                    "position_id": effective_position_id,
                    "requested_position_id": position_id,
                    "suite": config["suite"],
                    "task_query": config.get("task_query"),
                    "task_id": config.get("task_id"),
                    "seed": seed,
                    "official_init_state_index": info.get("official_init_state_index"),
                    "layout": info["layout"],
                    "state": info["state"],
                }
            )
            if logger is not None:
                logger.event(
                    "state_manifest_entry",
                    condition=condition,
                    episode=episode,
                    position_id=effective_position_id,
                    requested_position_id=position_id,
                    seed=seed,
                    layout=info["layout"],
                    state_dimension=int(np.asarray(info["state"]).size),
                )
    finally:
        env.close()
    save_state_manifest(output, records)
    if logger is not None:
        logger.artifact(output.with_suffix(".json"), kind="state_manifest_metadata")
        logger.artifact(output.with_suffix(".npz"), kind="state_manifest_states")
    return records


def _run_evaluation_impl(
    config: dict,
    position_config: dict,
    *,
    checkpoint: str,
    model_name: str,
    condition: str,
    episodes: int,
    output_dir: str | Path,
    logger: RunLogger,
    device: str = "cuda",
    n_action_steps: int | None = None,
    manifest_namespace: str | None = None,
    manifest_root: str | Path | None = None,
    video_namespace: str | None = None,
    metrics_filename: str | None = None,
    save_successes: bool | None = None,
    save_failures: bool = True,
    save_first_n: int = 0,
    strict_positions: bool = False,
    save_initial_frames: bool = False,
    task_id_label: int = -1,
) -> Path:
    from pi05_robustness.policies import PI05Inference

    output_dir = Path(output_dir)
    manifest_base = Path(manifest_root) if manifest_root is not None else output_dir / "state_manifests"
    if manifest_namespace:
        manifest_base = manifest_base / manifest_namespace
    manifest = manifest_base / condition
    if manifest.with_suffix(".json").exists():
        states = load_state_manifest(manifest)
        task_matches = all(
            record.get("suite") == config["suite"]
            and record.get("task_query") == config.get("task_query")
            and record.get("task_id") == config.get("task_id")
            for record in states
        )
        if len(states) < episodes or not task_matches:
            logger.event(
                "state_manifest_rebuild",
                reason="too_short" if len(states) < episodes else "task_mismatch",
                existing_entries=len(states),
                requested_episodes=episodes,
            )
            states = build_state_manifest(
                config,
                position_config,
                condition,
                episodes,
                manifest,
                logger=logger,
                allow_position_variants=not strict_positions,
            )
        else:
            logger.event("state_manifest_loaded", entries=len(states), path=str(manifest))
    else:
        states = build_state_manifest(
            config,
            position_config,
            condition,
            episodes,
            manifest,
            logger=logger,
            allow_position_variants=not strict_positions,
        )
    workspace = parse_workspace(position_config)
    env = make_env(
        config["suite"],
        config.get("task_query"),
        config.get("task_id"),
        image_size=config["image_size"],
        episode_length=config["episode_length"],
        control_mode=config["control_mode"],
        workspace=workspace,
        settle_steps=config.get("settle_steps", 15),
    )
    policy = PI05Inference(checkpoint, device=device, n_action_steps=n_action_steps)
    logger.event(
        "policy_loaded",
        checkpoint=checkpoint,
        model_name=model_name,
        device=device,
        task=env.task_description,
        n_action_steps=policy.n_action_steps,
    )
    rows = []
    try:
        for record in states[:episodes]:
            observation, _ = env.reset(seed=record["seed"], state=record["state"])
            policy.reset()
            tracker = StageTracker(env)
            latencies, inference_latencies, success = [], [], False
            logger.event(
                "episode_started",
                model=model_name,
                condition=condition,
                episode=record["episode"],
                state_id=f'{condition}:{record["episode"]}',
                position_id=record["position_id"],
                seed=record["seed"],
                layout=record.get("layout", {}),
            )
            video_group = video_namespace or model_name
            video_path = output_dir / "videos" / video_group / condition / (
                f'task_{task_id_label:02d}_{record["position_id"]}_{record["episode"]:04d}.mp4'
            )
            frames = []
            initial_frame_path = ""
            if save_initial_frames:
                import cv2

                main = observation["pixels"]["image"][::-1, ::-1].copy()
                wrist = observation["pixels"]["image2"][::-1, ::-1].copy()
                projected = env.project_world_point(
                    tracker.target_position, "agentview", main.shape[1], main.shape[0]
                )
                if projected is not None:
                    px, py = map(int, projected)
                    cv2.rectangle(main, (px - 18, py - 18), (px + 18, py + 18), (255, 0, 255), 3)
                initial = tiled_views(
                    main,
                    wrist,
                    [
                        f"condition={condition} | task={task_id_label}",
                        f"target={tracker.target} | position={record['position_id']}",
                    ],
                    status_mode="header",
                )
                initial_path = output_dir / "initial_frames" / video_group / condition / (
                    f'task_{task_id_label:02d}_{record["position_id"]}_{record["episode"]:04d}.png'
                )
                initial_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(initial_path), cv2.cvtColor(initial, cv2.COLOR_RGB2BGR))
                initial_frame_path = str(initial_path)
            for step in range(config["episode_length"]):
                action, latency = policy.select_action(observation, env.task_description)
                observation, reward, terminated, truncated, info = env.step(action)
                latencies.append(latency)
                if policy.last_replanned:
                    inference_latencies.append(latency)
                tracker.update(observation)
                success = bool(info.get("is_success"))
                views = observation["pixels"]
                frames.append(
                    tiled_views(
                        views["image"][::-1, ::-1],
                        views["image2"][::-1, ::-1],
                        [
                            f"model={model_name} | condition={condition} | location={record['position_id']}",
                            f"step={step} | latency={latency:.1f} ms | success={success}",
                            f"n_action_steps={policy.n_action_steps} | replan={policy.last_replanned}",
                            (
                                f"selected={tracker.first_selected_object or '-'} | "
                                f"grasped={tracker.grasped} | dropped={tracker.dropped}"
                            ),
                            f"command={env.task_description}",
                        ],
                    )
                )
                robot_state = observation["robot_state"]
                logger.event(
                    "rollout_step",
                    model=model_name,
                    condition=condition,
                    episode=record["episode"],
                    step=step,
                    action=action,
                    reward=float(reward),
                    success=success,
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                    latency_ms=float(latency),
                    eef_position=robot_state["eef"]["pos"],
                    gripper_qpos=robot_state["gripper"]["qpos"],
                    first_selected_object=tracker.first_selected_object,
                    target_selected=tracker.selected,
                    grasped=tracker.grasped,
                    dropped=tracker.dropped,
                    replan=policy.last_replanned,
                    n_action_steps=policy.n_action_steps,
                )
                if terminated or truncated or success:
                    break
            state_id = f'task_{task_id_label:02d}:{condition}:{record["episode"]}'
            effective_save_successes = (
                config["evaluation"].get("save_successes", False)
                if save_successes is None
                else save_successes
            )
            save_video = (
                ((not success) and save_failures)
                or (success and effective_save_successes)
                or int(record["episode"]) < save_first_n
            )
            if save_video:
                with VideoWriter(video_path, config["fps"]) as writer:
                    for frame in frames:
                        writer.add(frame)
                saved_video = str(video_path)
            else:
                saved_video = ""
            rows.append(
                EpisodeMetrics(
                    model=model_name,
                    condition=condition,
                    position_id=record["position_id"],
                    state_id=state_id,
                    success=success,
                    target_selected=tracker.selected,
                    wrong_object_selected=tracker.wrong_object_selected,
                    first_selected_object=tracker.first_selected_object,
                    grasped=tracker.grasped,
                    dropped=tracker.dropped,
                    placed=success,
                    steps=len(latencies),
                    latency_mean_ms=float(np.mean(latencies)),
                    latency_p95_ms=float(np.percentile(latencies, 95)),
                    video_path=saved_video,
                    failure_reason=classify_failure(tracker, success),
                    latency_samples_ms=json.dumps([round(value, 6) for value in latencies]),
                    task_id=task_id_label,
                    task=tracker.target,
                    command=env.task_description,
                    alignment_reached=tracker.aligned,
                    min_target_distance_m=float(tracker.min_target_distance),
                    n_action_steps=policy.n_action_steps,
                    inference_calls=len(inference_latencies),
                    inference_latency_mean_ms=(
                        float(np.mean(inference_latencies)) if inference_latencies else 0.0
                    ),
                    inference_latency_total_ms=float(np.sum(inference_latencies)),
                    initial_frame_path=initial_frame_path,
                )
            )
            logger.event(
                "episode_completed",
                **vars(rows[-1]),
            )
            print(
                f"[{model_name}/{condition}] {len(rows)}/{episodes} "
                f"success={success} steps={len(latencies)} latency={np.mean(latencies):.1f}ms"
            )
    finally:
        env.close()
    csv_path = output_dir / (metrics_filename or f"metrics_{model_name}_{condition}.csv")
    write_metrics(rows, csv_path)
    logger.artifact(csv_path, kind="episode_metrics_csv", rows=len(rows))
    logger.event(
        "evaluation_completed",
        model=model_name,
        condition=condition,
        episodes=len(rows),
        successes=sum(row.success for row in rows),
        success_rate=float(np.mean([row.success for row in rows])),
    )
    return csv_path


def run_evaluation(
    config: dict,
    position_config: dict,
    *,
    checkpoint: str,
    model_name: str,
    condition: str,
    episodes: int,
    output_dir: str | Path,
    device: str = "cuda",
    n_action_steps: int | None = None,
    manifest_namespace: str | None = None,
    manifest_root: str | Path | None = None,
    video_namespace: str | None = None,
    metrics_filename: str | None = None,
    save_successes: bool | None = None,
    save_failures: bool = True,
    save_first_n: int = 0,
    strict_positions: bool = False,
    save_initial_frames: bool = False,
    task_id_label: int = -1,
) -> Path:
    config_paths = [
        Path(__file__).resolve().parents[2] / "configs/experiment.yaml",
        Path(__file__).resolve().parents[2] / "configs/position_sets.yaml",
        Path(__file__).resolve().parents[2] / "configs/content.yaml",
    ]
    with RunLogger(
        f"evaluation_{model_name}_{condition}",
        config_paths=config_paths,
        context={
            "checkpoint": checkpoint,
            "model": model_name,
            "condition": condition,
            "episodes": episodes,
            "device": device,
            "seed": config.get("seed"),
            "n_action_steps": n_action_steps,
            "manifest_namespace": manifest_namespace,
        },
    ) as logger:
        return _run_evaluation_impl(
            config,
            position_config,
            checkpoint=checkpoint,
            model_name=model_name,
            condition=condition,
            episodes=episodes,
            output_dir=output_dir,
            logger=logger,
            device=device,
            n_action_steps=n_action_steps,
            manifest_namespace=manifest_namespace,
            manifest_root=manifest_root,
            video_namespace=video_namespace,
            metrics_filename=metrics_filename,
            save_successes=save_successes,
            save_failures=save_failures,
            save_first_n=save_first_n,
            strict_positions=strict_positions,
            save_initial_frames=save_initial_frames,
            task_id_label=task_id_label,
        )
