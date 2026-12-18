from __future__ import annotations

def normalized_to_pixels(x: float, y: float, width: int, height: int) -> tuple[int, int]:
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        raise ValueError(f"Normalized coordinate out of range: ({x}, {y})")
    px = min(width - 1, max(0, round(x / 1000 * width)))
    py = min(height - 1, max(0, round(y / 1000 * height)))
    return px, py


def point_in_range(point: tuple[float, float]) -> bool:
    return all(0 <= coordinate <= 1000 for coordinate in point)


def bbox_is_valid(box: tuple[float, float, float, float]) -> bool:
    x1, y1, x2, y2 = box
    return all(0 <= value <= 1000 for value in box) and x1 < x2 and y1 < y2
