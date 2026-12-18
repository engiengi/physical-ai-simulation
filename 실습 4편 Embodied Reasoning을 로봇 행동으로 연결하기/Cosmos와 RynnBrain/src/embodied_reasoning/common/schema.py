from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from embodied_reasoning.common.io import write_json


ParseStatus = Literal["success", "partial", "failed", "not_applicable"]


@dataclass
class RunInfo:
    model_id: str
    model_revision: str | None
    task: str
    input_path: str
    instruction: str
    seed: int
    started_at_utc: str
    latency_seconds: float
    peak_memory_mb: float | None = None
    prompt: str | None = None
    host: str | None = None
    git_revision: str | None = None
    framework_revision: str | None = None


@dataclass
class ModelResult:
    run: RunInfo
    raw_output: str
    parsed: dict[str, Any] = field(default_factory=dict)
    parse_status: ParseStatus = "failed"
    warnings: list[str] = field(default_factory=list)
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        return write_json(path, self.to_dict())


REQUIRED_TOP_LEVEL_FIELDS = {
    "schema_version",
    "run",
    "raw_output",
    "parsed",
    "parse_status",
    "warnings",
}


def validate_result(value: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    missing = sorted(REQUIRED_TOP_LEVEL_FIELDS - value.keys())
    if missing:
        errors.append(f"missing top-level fields: {', '.join(missing)}")
    if value.get("parse_status") not in {"success", "partial", "failed", "not_applicable"}:
        errors.append("invalid parse_status")
    if not isinstance(value.get("raw_output"), str):
        errors.append("raw_output must be a string")
    if not isinstance(value.get("parsed"), dict):
        errors.append("parsed must be an object")
    if not isinstance(value.get("warnings"), list):
        errors.append("warnings must be an array")
    return errors
