#!/usr/bin/env python3
"""Validate trace-to-command alignment; export actual model values for teaching."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_snapshot(directory):
    def restore(item):
        if isinstance(item, dict):
            if "array_file" in item:
                array = np.load(directory / item["array_file"], allow_pickle=False)
                if list(array.shape) != item["shape"] or str(array.dtype) != item["dtype"]:
                    raise ValueError("Array does not match its manifest")
                return array
            return {key: restore(value) for key, value in item.items()}
        if isinstance(item, list):
            return [restore(value) for value in item]
        return item
    return restore(json.loads((directory / "index.json").read_text()))


def summarize(root):
    trace = root / "trace"
    events = [json.loads(line) for line in (trace / "events.jsonl").read_text().splitlines()]
    inferences = [x for x in events if x["event"] == "inference"]
    returned = [x for x in events if x["event"] == "returned_action"]
    if not inferences or not returned:
        raise ValueError("Trace contains no actual inference/returned commands")
    if len({x["episode"] for x in returned}) != 1:
        raise ValueError("This export requires exactly one episode")
    chunks = {}
    for event in inferences:
        cid = event["chunk_id"]
        chunks[cid] = read_snapshot(trace / f"chunk_{cid:04d}_environment_command")
    for event in returned:
        expected = chunks[event["chunk_id"]][:, event["chunk_offset"]]
        np.testing.assert_array_equal(expected, np.asarray(event["command"]))
    report = {"inferences": len(inferences), "returned_commands": len(returned),
              "all_returned_commands_match_chunk": True,
              "control_dt": sorted({x["control_dt"] for x in returned}),
              "note": "Commands returned to env.step, not joint measurements. Video frame alignment must also be checked.",
              "chunks": []}
    rows = []
    for event in inferences:
        cid = event["chunk_id"]
        output = read_snapshot(trace / f"chunk_{cid:04d}_model_output")
        report["chunks"].append({**event, "output_shapes": {k: list(v.shape) for k, v in output.items()},
                                 "environment_command_shape": list(chunks[cid].shape)})
        for key, value in output.items():
            if value.ndim != 3 or value.shape[0] != 1:
                raise ValueError(f"Unexpected output shape: {key}: {value.shape}")
            for step, vector in enumerate(value[0]):
                for component, number in enumerate(vector):
                    rows.append([cid, event["episode"], event["episode_step"], step, key, component, float(number)])
    (root / "trace_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    with (root / "model_output_values.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["chunk_id", "episode", "observation_step", "prediction_step", "field", "component", "value"])
        writer.writerows(rows)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    result = summarize(args.run_directory)
    print(json.dumps({k: v for k, v in result.items() if k != "chunks"}, indent=2))
