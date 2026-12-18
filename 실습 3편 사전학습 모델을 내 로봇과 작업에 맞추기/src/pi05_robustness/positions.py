from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class Workspace:
    x: tuple[float, float]
    y: tuple[float, float]
    min_separation: float
    max_target_reach: float


@dataclass(frozen=True)
class PositionSet:
    id: str
    target_xy: tuple[float, float]
    permutation: int


def parse_workspace(config: dict) -> Workspace:
    raw_workspace = config["workspace"]
    return Workspace(
        x=tuple(raw_workspace["x"]),
        y=tuple(raw_workspace["y"]),
        min_separation=float(raw_workspace["min_separation"]),
        max_target_reach=float(raw_workspace["max_target_reach"]),
    )


def parse_position_sets(config: dict, condition: str) -> tuple[Workspace, list[PositionSet]]:
    workspace = parse_workspace(config)
    sets = [
        PositionSet(
            id=item["id"],
            target_xy=tuple(float(v) for v in item["target_xy"]),
            permutation=int(item["permutation"]),
        )
        for item in config[condition]
    ]
    return workspace, sets


def cyclic_permute(points: np.ndarray, shift: int) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if len(points) == 0:
        return points.copy()
    return np.roll(points, shift % len(points), axis=0)


def validate_layout(
    target_xy: Iterable[float], distractor_xy: np.ndarray, workspace: Workspace
) -> list[str]:
    target = np.asarray(tuple(target_xy), dtype=float)
    distractors = np.asarray(distractor_xy, dtype=float).reshape(-1, 2)
    reasons: list[str] = []
    all_points = np.vstack([target, distractors])
    if np.any(all_points[:, 0] < workspace.x[0]) or np.any(all_points[:, 0] > workspace.x[1]):
        reasons.append("workspace_x")
    if np.any(all_points[:, 1] < workspace.y[0]) or np.any(all_points[:, 1] > workspace.y[1]):
        reasons.append("workspace_y")
    if np.linalg.norm(target) > workspace.max_target_reach:
        reasons.append("target_unreachable")
    for i in range(len(all_points)):
        for j in range(i + 1, len(all_points)):
            if np.linalg.norm(all_points[i] - all_points[j]) < workspace.min_separation:
                reasons.append(f"collision:{i}:{j}")
    return reasons
