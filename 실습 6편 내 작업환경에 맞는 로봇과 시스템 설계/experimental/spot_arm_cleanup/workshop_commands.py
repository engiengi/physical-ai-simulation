"""Bounded Korean commands for the Spot+Arm workshop; no API calls or replay."""
import math
import re

OBJECTS = {
    "hammer": {"label": "빨간 망치", "aliases": ("빨간 망치", "빨강 망치", "망치"), "area": "A", "index": 0},
    "screwdriver": {"label": "파란 드라이버", "aliases": ("파란 드라이버", "파랑 드라이버", "드라이버"), "area": "B", "index": 1},
}


def parse_instruction(text):
    """Return a question with no actions when a target or action is ambiguous."""
    if not isinstance(text, str) or not text.strip() or len(text) > 2000:
        raise ValueError("명령은 1~2000자의 문장으로 입력하세요.")
    text = text.strip()
    def clarify(question):
        return {"status": "clarification_required", "question": question, "actions": []}
    if any(w in text for w in ("종료", "끝내")):
        if text not in ("종료", "끝내", "종료해", "끝내줘"):
            return clarify("종료할까요, 물체를 옮길까요? 한 명령씩 입력하세요.")
        return {"status": "accepted", "actions": [{"name": "stop", "arguments": {}}]}
    if "속도" in text:
        values = re.findall(r"(?<![\w.\-])(?:\d+(?:\.\d+)?)(?=\s*(?:m/s|미터/초))", text)
        if len(values) != 1 or any(w in text for w in ("후진", "옮", "선반")):
            return clarify("속도만 먼저 지정하세요. 예: 전진 속도를 0.35 m/s로 바꿔줘")
        speed = float(values[0])
        if not math.isfinite(speed) or not .35 <= speed <= .5:
            return clarify("보행 속도는 0.35~0.50 m/s 사이에서 지정하세요.")
        return {"status": "accepted", "actions": [{"name": "workshop_speed", "arguments": {"speed_m_s": speed}}]}
    directions = [w for w in ("전진", "후진") if w in text]
    if directions:
        values = re.findall(r"(?<![\w.\-])(?:\d+(?:\.\d+)?)(?=\s*(?:m(?!/)|미터))", text)
        if len(directions) != 1 or len(values) != 1 or "선반" in text:
            return clarify("방향과 거리를 하나씩 지정하세요. 예: 0.3 m 전진해")
        distance = float(values[0])
        if not .05 <= distance <= 1.0:
            return clarify("한 번에 0.05~1.00 m를 이동할 수 있습니다.")
        return {"status": "accepted", "actions": [{"name": "move_base", "arguments": {"direction": "forward" if directions[0] == "전진" else "backward", "distance_m": distance}}, {"name": "finish", "arguments": {}}]}
    found = [key for key, spec in OBJECTS.items() if any(alias in text for alias in spec["aliases"])]
    shelves = re.findall(r"선반\s*([ABab])|([ABab])\s*선반", text)
    shelves = {a.upper() or b.upper() for a, b in shelves}
    if len(found) != 1:
        return clarify("빨간 망치와 파란 드라이버 중 어떤 물체를 옮길까요?")
    if len(shelves) != 1:
        return clarify("선반 A와 선반 B 중 어디에 내려놓을까요?")
    if not any(w in text for w in ("옮", "놓", "운반", "가져", "집")):
        return clarify("선택한 물체를 선반으로 옮길까요? 원하는 동작을 적어 주세요.")
    if (found[0] == "hammer" and any(w in text for w in ("파란", "파랑"))) or (found[0] == "screwdriver" and any(w in text for w in ("빨간", "빨강"))):
        return clarify("빨간 망치와 파란 드라이버가 있습니다. 색과 물체 이름을 함께 확인해 주세요.")
    key = found[0]; shelf = next(iter(shelves)); spec = OBJECTS[key]
    actions = [
        {"name": "workshop_select", "arguments": {"object": key, "shelf": shelf}},
        {"name": "move_to_area", "arguments": {"area": spec["area"]}},
        {"name": "collect", "arguments": {}},
        {"name": "go_to_bin", "arguments": {}},
        {"name": "unload", "arguments": {}},
        {"name": "finish", "arguments": {}},
    ]
    return {"status": "accepted", "object": key, "shelf": shelf, "actions": actions}


def movement_goal(position, yaw, anchor, direction, distance):
    """One-metre practice steps inside the separate clear movement lane."""
    if direction not in ('forward', 'backward') or not .05 <= distance <= 1.0:
        raise ValueError('전진 또는 후진 거리 0.05~1.00 m를 지정하세요.')
    sign = 1 if direction == 'forward' else -1
    goal = [float(position[0] + sign * distance * math.cos(yaw)),
            float(position[1] + sign * distance * math.sin(yaw)), float(yaw)]
    if abs(goal[0] - anchor[0]) > 1.4 or abs(goal[1] - anchor[1]) > .45:
        raise ValueError('이동 실습 통로를 벗어납니다. 시작 위치 쪽으로 돌아오세요.')
    return goal


def transfer_route(position, destination, lane_y):
    """Use the clear lane, keeping the robot out of the other tool's grasp area."""
    goals = [[float(position[0]), float(lane_y), 0.],
             [float(destination[0]), float(lane_y), 0.], list(map(float, destination))]
    route = []
    previous = position
    for goal in goals:
        if math.hypot(goal[0]-previous[0], goal[1]-previous[1]) >= .12:
            route.append(goal);previous = goal
    return route or [list(map(float, destination))]
