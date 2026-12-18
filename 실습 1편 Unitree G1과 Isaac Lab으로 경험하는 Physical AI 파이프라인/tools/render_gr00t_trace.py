#!/usr/bin/env python3
"""Render real trace arrays and synchronized episode footage (no fabricated values)."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from summarize_gr00t_trace import read_snapshot, summarize


def render(root):
    report = summarize(root)
    events = [json.loads(x) for x in (root / "trace/events.jsonl").read_text().splitlines()]
    commands = [x for x in events if x["event"] == "returned_action"]
    chunks = {x["chunk_id"]: x for x in report["chunks"]}
    config = read_snapshot(root / "trace/configuration")
    if config["action_horizon"] != 50 or config["action_chunk_length"] != 50:
        raise ValueError("This G1 teaching layout requires the pinned 50/50 configuration")
    metrics = json.loads((root / "metrics.json").read_text())
    success = metrics["success_rate"] == 1.0
    inputs = {x["chunk_id"]: read_snapshot(root / "trace" / f'chunk_{x["chunk_id"]:04d}_input')
              for x in report["chunks"]}
    outputs = {x["chunk_id"]: read_snapshot(root / "trace" / f'chunk_{x["chunk_id"]:04d}_model_output')
               for x in report["chunks"]}
    capture = cv2.VideoCapture(str(root / "rl-video-episode-0.mp4"))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    dt = report["control_dt"][0]
    # Recorder: reset observation at index 0; then each env.step observation;
    # auto-reset observation is removed from the completed episode.
    if frames != len(commands) or not np.isclose(fps * dt, 1):
        raise ValueError("Frame count/rate differs from the checked recorder timeline")
    media = root / "lecture_media"
    media.mkdir(exist_ok=True)
    writer = cv2.VideoWriter(str(media / "trace_comparison_raw.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (1600, 900))
    if not writer.isOpened():
        raise RuntimeError("Could not open video writer")
    sampled = []
    for index, command in enumerate(commands):
        ok, frame = capture.read()
        if not ok:
            raise ValueError("Missing video frame")
        cid, offset = command["chunk_id"], command["chunk_offset"]
        obs, out = inputs[cid], outputs[cid]
        ego = obs["video"]["ego_view"][0, 0]
        canvas = np.full((900, 1600, 3), 246, np.uint8)
        def text(value, xy, scale=.7, color=(40, 40, 40)):
            cv2.putText(canvas, value, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        text("GR00T N1.6 | actual input / predicted action / simulation", (35, 40), 1)
        text(f"Simulation t={index * dt:.2f}s | observation step={chunks[cid]['episode_step']} | chunk={cid:02d} | command={offset + 1}/50", (35, 78))
        canvas[130:445, 30:450] = cv2.resize(cv2.cvtColor(ego, cv2.COLOR_RGB2BGR), (420, 315))
        text("Policy head-camera input (held per chunk)", (30, 115), .6)
        canvas[130:670, 600:1560] = cv2.resize(frame, (960, 540))
        text("Simulation observation before the displayed command", (600, 115), .65)
        text("MODEL OUTPUT: left_arm [1, 50, 7]", (30, 490), .65)
        text("left_shoulder_pitch_joint target (rad)", (30, 523), .6)
        for row, step in enumerate([0, 24, 49]):
            text(f"step {step + 1:2d}: {out['left_arm'][0, step, 0]:+.4f}", (45, 560 + row * 34), .72)
        text(f"Current command: {out['left_arm'][0, offset, 0]:+.4f} rad", (30, 683), .7, (170, 80, 20))
        text("One inference: 50 control points | dt=0.02s | next observation every 1.00s", (30, 738), .72)
        text("Actual arrays shown after model postprocessing; commands are targets, not measured angles.", (30, 779), .65)
        text(f"Run: {root.name} | duration={frames / fps:.2f}s | task success={success}", (30, 822), .65)
        text("Composite reconstructed from the same run's video and trace; not a live UI recording.", (30, 863), .62)
        writer.write(canvas)
        if index in [0, 250, 500, 750, 1000, 1250, 1499]:
            cv2.imwrite(str(media / f"simulation_{index:04d}.png"), frame)
            sampled.append(cv2.resize(frame, (640, 360)))
        if offset == 0:
            cv2.imwrite(str(media / f"input_chunk_{cid:02d}.png"), cv2.cvtColor(ego, cv2.COLOR_RGB2BGR))
            if cid in [0, 5, 10, 15, 20, 25]:
                cv2.imwrite(str(media / f"comparison_chunk_{cid:02d}.png"), canvas)
    writer.release()
    capture.release()
    while len(sampled) % 2:
        sampled.append(np.zeros_like(sampled[0]))
    cv2.imwrite(str(media / "contact_sheet.png"), np.vstack([np.hstack(sampled[i:i+2]) for i in range(0, len(sampled), 2)]))
    (media / "alignment.json").write_text(json.dumps({"video_frames": frames, "fps": fps,
        "control_dt": dt, "frame_i": "observation before command i; last reset frame excluded",
        "input_frame": "last actual model input held until next inference", "time_axis": "simulation time",
        "source": "policy_runner.CameraObservationVideoWrapper + AutoResetRecordVideo",
        "run": root.name}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory", type=Path)
    render(parser.parse_args().run_directory)
