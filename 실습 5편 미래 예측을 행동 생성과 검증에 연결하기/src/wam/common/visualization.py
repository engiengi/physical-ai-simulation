
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
import html
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/wam-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from wam.common.action_utils import tau_channels
from wam.common.io import read_json
from wam.common.video_utils import labeled, read_frame


def action_plot(actions, path, tau=False, synthetic=False):
    groups = tau_channels(actions) if tau else {"Action channels (native units)": actions}
    fig, axes = plt.subplots(len(groups), 1, figsize=(10, 2.3 * len(groups)), squeeze=False)
    for ax, (name, data) in zip(axes.flat, groups.items()):
        labels = (["x", "y", "z"] if name.endswith("_xyz") else
                  ["qx", "qy", "qz", "qw"] if "quaternion" in name else
                  ["gripper"] if name.endswith("_gripper") else
                  [f"ch{i}" for i in range(data.shape[1])])
        for column, label in enumerate(labels):
            ax.plot(data[:, column], label=label)
        ax.legend(loc="upper right", ncol=min(4, len(labels)), fontsize=8)
        ax.set_title(name)
        ax.set_xlabel("Action step (not seconds)")
        ax.grid(alpha=.2)
    if synthetic:
        fig.suptitle("SYNTHETIC PROTOCOL TEST — NOT MODEL INFERENCE", color="darkred")
    fig.tight_layout(rect=(0, 0, 1, .98) if synthetic else None)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def render_run(folder):
    folder = Path(folder)
    r = read_json(folder / "result.json")
    if (folder / "actions.npy").exists():
        action_plot(np.load(folder / "actions.npy", allow_pickle=False), folder / "actions.png", r["model"] in ("tau0_vam", "tau0_simulator"), r.get("synthetic", False))
    if (folder / "engine_actions.npy").exists():
        action_plot(np.load(folder / "engine_actions.npy", allow_pickle=False), folder / "engine_actions.png", synthetic=r.get("synthetic", False))
    views = sorted((folder / "input").glob("camera_*.png"))
    if views:
        tiles = [labeled(read_frame(p), p.stem) for p in views]
        Image.fromarray(np.concatenate(tiles, axis=1)).save(folder / "input_views.png")
    if (folder / "progress.npy").exists():
        reward = np.load(folder / "progress.npy", allow_pickle=False)
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(reward, marker="o")
        ax.set(title="Simulator progress prediction (not measured success)", xlabel="Prediction index", ylabel="Native score")
        fig.tight_layout()
        fig.savefig(folder / "progress.png", dpi=140)
        plt.close(fig)
    links = []
    for p in sorted(folder.glob("*.png")):
        links.append(f'<h3>{html.escape(p.name)}</h3><img width="95%" src="{html.escape(p.name)}">')
    for p in sorted(folder.rglob("*.mp4")):
        rel = p.relative_to(folder).as_posix()
        links.append(f'<h3>{html.escape(rel)}</h3><video width="90%" src="{html.escape(rel)}" controls></video>')
    body = f'<h1>{html.escape(r["model"])} — {html.escape(r["status"])}</h1>'
    if r.get("synthetic"):
        body += '<h2>SYNTHETIC PROTOCOL TEST — NOT MODEL INFERENCE</h2>'
    if r.get("error"):
        body += f'<pre>{html.escape(r["error"])}</pre>'
    body += f'<p>{html.escape(r.get("instruction", ""))}</p><pre>{html.escape(str(r.get("warnings", [])))}</pre>'
    (folder / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>WAM experiment</title>' + body + "\n".join(links), encoding="utf-8")


def candidate_page(root, rows):
    root = Path(root)
    cards = []
    for row in rows:
        name = row["candidate"]
        safe = html.escape(name)
        videos = ''.join(f'<video width="100%" controls src="{safe}/{html.escape(path)}"></video>'
                         for path in row.get("future_videos", []))
        if not videos:
            videos = '<p>Full future video was not collected. Final frames are shown separately.</p>'
        cards.append(f'<section style="flex:1;min-width:240px"><h2>{safe}</h2><p>Predicted progress: {row.get("score")}</p>'
                     f'<a href="{safe}/index.html">Input / Action / Future</a>'
                     f'<img width="100%" src="{safe}/final_frames.png">'
                     + videos + '</section>')
    (root / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Tau candidates</title>'
        + ('<h2>SYNTHETIC TEST — NOT MODEL INFERENCE</h2>' if any(r.get("synthetic") for r in rows) else '') +
        '<h1>Same observation / independent candidates</h1><p>Selection uses final predicted progress, not measured task success.</p>'
        '<div style="display:flex;gap:16px">' + "".join(cards) + '</div>', encoding="utf-8")


def coupling_page(root, rows):
    root = Path(root)
    cards = []
    for row in rows:
        name = html.escape(row["mode"])
        body = f'<section style="flex:1;min-width:280px"><h2>{name}</h2>'
        body += f'<p>Trained mask: {html.escape(row["mask"])}</p><p>Latency: {row.get("latency_seconds")} s</p>'
        if row.get("result"):
            body += f'<a href="{name}/index.html">Input / Action / Future</a>'
            for video in row.get("future_videos", []):
                body += f'<video width="100%" controls src="{name}/{html.escape(video)}"></video>'
            plot = root / row["mode"] / "engine_actions.png"
            if plot.exists():
                body += f'<img width="100%" src="{name}/engine_actions.png">'
        else:
            body += '<p>PLAN ONLY — no inference performed</p>'
        cards.append(body + '</section>')
    (root / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>OpenWAM coupling</title>'
        '<h1>World / Action coupling comparison</h1>'
        '<p>Offline outputs do not measure task success. Future quality needs an aligned reference.</p>'
        '<div style="display:flex;gap:20px">' + ''.join(cards) + '</div>', encoding="utf-8")
