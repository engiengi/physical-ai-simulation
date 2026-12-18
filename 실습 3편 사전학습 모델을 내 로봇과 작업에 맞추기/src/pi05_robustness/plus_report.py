"""Build lecture evidence only after every predeclared paired rollout exists."""
from __future__ import annotations

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


import json
import subprocess
from pathlib import Path

import numpy as np

from pi05_robustness.plus_evaluation import report, save_json

CATEGORY_LABELS = {
    "Original": "Original", "Background Textures": "Background", "Camera Viewpoints": "Viewpoint",
    "Language Instructions": "Language", "Light Conditions": "Lighting", "Objects Layout": "Layout",
    "Robot Initial States": "Robot start", "Sensor Noise": "Sensor noise",
}


def browser_video(source: Path, destination: Path) -> None:
    """Make a presentation-compatible H.264 copy without changing time or frames."""
    subprocess.run(['ffmpeg', '-nostdin', '-y', '-v', 'error', '-i', str(source),
                    '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(destination)], check=True)


def paired_video(output: Path, case_id: str, destination: Path) -> None:
    """Show synchronized simulator steps; explicitly mark frozen terminal frames."""
    import cv2
    from PIL import Image, ImageDraw

    from pi05_robustness.video import VideoWriter

    caps = [cv2.VideoCapture(str(latest_output(output / 'runs' / f'n{n:02d}' / case_id / 'result_video/rollout.mp4')))
            for n in (10, 50)]
    try:
        if not all(c.isOpened() for c in caps):
            raise ValueError("Missing paired rollout video")
        fps = [c.get(cv2.CAP_PROP_FPS) for c in caps]
        if max(fps) - min(fps) > 0.01:
            raise ValueError("Pair has different FPS")
        last = [None, None]
        with VideoWriter(destination, fps[0]) as video:
            for _ in range(max(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps)):
                panels = []
                for i, c in enumerate(caps):
                    ok, frame = c.read()
                    if ok:
                        last[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    if last[i] is None:
                        raise ValueError("Empty video")
                    panel = Image.fromarray(last[i].copy())
                    if not ok:
                        d = ImageDraw.Draw(panel)
                        d.rectangle((0, panel.height - 23, panel.width, panel.height), fill="#14253c")
                        d.text((8, panel.height - 20), "EPISODE ENDED - final frame held", fill="white")
                    panels.append(np.asarray(panel))
                video.add(np.concatenate(panels, axis=1))
    finally:
        for c in caps:
            c.release()


def build(output: Path) -> dict:
    manifest = json.loads((output / "manifest.json").read_text())
    summary = report(manifest, output)
    if not summary["complete"]:
        raise ValueError(f"Lecture export requires all {summary['planned']} runs; got {summary['completed']}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = new_output(output/'lecture')
    categories = ["Original", *manifest["config"]["categories"]]
    rows = [json.loads(p.read_text()) for n in manifest['config']['n_action_steps'] for p in sorted(latest_output(output/'runs'/f'n{n:02d}').glob('*/result.json')) if latest_output(p)==p]
    groups = {(g["n_action_steps"], g["category"]): g for g in summary["groups"]}
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(11.8, 3.6), layout="constrained")
    values = [100 * groups[50, c]["success_rate"] for c in categories]
    bars = ax.bar([CATEGORY_LABELS[c] for c in categories], values,
                  color=["#737f90"] + ["#2365be"] * 7, width=.65)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Success (%)")
    ax.bar_label(bars, labels=[f"{groups[50,c]['successes']}/20" for c in categories], padding=4)
    ax.tick_params(axis="x", labelsize=11)
    fig.savefig(directory / "category_success_n50.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.8), layout="constrained")
    ns = [5, 10, 20, 50]
    for c in categories:
        axes[0].plot(ns, [100 * groups[n,c]["success_rate"] for n in ns], 'o-',
                     label=CATEGORY_LABELS[c], markersize=4)
        axes[1].plot(ns, [groups[n,c]["mean_policy_calls"] for n in ns], 'o-', markersize=4)
    for ax in axes:
        ax.set_xticks(ns)
        ax.set_xlabel("Executed actions per policy call (n)")
        ax.grid(alpha=.15)
    axes[0].set_ylabel("Success (%)")
    axes[0].set_ylim(0, 105)
    axes[1].set_ylabel("Mean policy calls / episode")
    axes[0].legend(fontsize=8, ncol=2, loc="lower left")
    fig.savefig(directory / "success_and_calls.png", dpi=180)
    plt.close(fig)

    by_key = {(r["case_id"], r["n_action_steps"]): r for r in rows}
    disagreements = [c for c in manifest["cases"]
                     if by_key[c["case_id"], 10]["success"] != by_key[c["case_id"], 50]["success"]]
    # Illustration selection is explicitly after evaluation, not an estimate.
    disagreements.sort(key=lambda c: (c["category"] == "Original",
                                       not by_key[c["case_id"], 10]["success"], c["case_id"]))
    selected = disagreements[0] if disagreements else manifest["cases"][0]
    paired_video(output, selected["case_id"], directory / "paired_n10_n50_source.mp4")
    browser_video(directory / "paired_n10_n50_source.mp4", directory / "paired_n10_n50.mp4")
    candidates = []
    for c in categories[1:]:
        failures = [r for r in rows if r["n_action_steps"] == 50 and r["category"] == c and not r["success"]]
        if failures:
            candidates.append(failures[0])
    evidence = {
        "manifest_sha256": manifest["manifest_sha256"], "complete": True,
        "rollouts": len(rows), "groups": summary["groups"],
        "paired_case": selected,
        "paired_results": [by_key[selected["case_id"], n] for n in (10, 50)],
        "selection_note": "Illustrative success-disagreement chosen after evaluation; not representative frequency",
        "video_timing": "20-Hz simulator steps; inference wall time excluded; ended panel explicitly frozen",
        "failure_candidates_for_manual_review": candidates,
        "visual_review_complete": False,
    }
    save_json(directory / "evidence.json", evidence)
    return evidence
