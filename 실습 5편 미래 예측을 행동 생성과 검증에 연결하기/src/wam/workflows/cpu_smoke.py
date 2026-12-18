
from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Protocol + visualization smoke test. Synthetic server responses, NO model inference."""
import argparse
import json
import sys
import threading
from pathlib import Path

ROOT = _wam_root
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image, ImageDraw
from websockets.sync.server import serve
from wam.common.io import read_json, write_json
from wam.common.runner import run
from wam.common.video_utils import write_video
from wam.common.websocket_client import pack, unpack


def create_fixture(folder, model):
    folder.mkdir(parents=True)
    image = Image.new("RGB", (320, 192), "#14243c")
    ImageDraw.Draw(image).text((20, 70), "SYNTHETIC PROTOCOL TEST - NOT MODEL OUTPUT", fill="white")
    image.save(folder / "image.png")
    if model == "dreamzero":
        state, layout, names, extra = [0] * 14, "droid_cartesian6_gripper1_joint7", ["exterior_1", "exterior_2", "wrist"], {}
    elif model == "openwam":
        state, layout, names, extra = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1], "libero_eef_xyz_rot6d_open_scale10", ["head", "left_wrist"], {}
    else:
        state, layout = [0, 0, 0, 0, 0, 0, 1] * 2, "dual_eef_xyz_xyzw"
        names, extra = ["head", "left_wrist", "right_wrist"], {"gripper_states": [0, 120]}
    write_json(folder / "observation.json", {"schema_version": 1, "synthetic": True,
               "instruction": "Synthetic transport test", "cameras": {n: "image.png" for n in names},
               "state": state, "state_layout": layout, "extra": extra})
    return folder / "observation.json"


def smoke(root):
    root = Path(root).resolve()
    root = new_output(root)
    native = np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, .5] * 2, (8, 1)).astype(np.float32)
    for model in ("dreamzero", "tau0_vam", "tau0_simulator", "openwam"):
        obs = create_fixture(root / "fixtures" / model, model)
        server_dir = root / "server_artifacts" / model
        server_dir.mkdir(parents=True)
        def handler(ws):
            if model != "openwam":
                ws.send(pack({"synthetic": True}))
            for message in ws:
                payload = json.loads(message) if model == "openwam" else unpack(message)
                endpoint = payload.get("type", payload.get("endpoint", "infer"))
                if endpoint == "ping":
                    ws.send(json.dumps({"type": "pong", "synthetic": True}))
                    continue
                if endpoint == "reset":
                    ws.send(json.dumps({"type": "reset_ack"}) if model == "openwam" else pack({}))
                    continue
                frame = np.asarray(Image.open(obs.parent / "image.png"))
                write_video(server_dir / "predicted_future.mp4", np.stack([frame] * 8), 8)
                if model == "tau0_simulator":
                    reply = {"results": [np.zeros((3, 3, 192, 256), dtype=np.float32), np.array([.1, .3], dtype=np.float32)]}
                elif model == "tau0_vam":
                    reply = {"actions": native}
                elif model == "dreamzero":
                    reply = np.zeros((24, 8), dtype=np.float32)
                else:
                    np.save(server_dir / "action_chunk_engine.npy", np.zeros((8, 10), dtype=np.float32))
                    reply = {"type": "action", "action": [0] * 10}
                ws.send(json.dumps(reply) if model == "openwam" else pack(reply))
        with serve(handler, "127.0.0.1", 0, compression=None, max_size=64 * 1024 * 1024) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                out = run(model, obs, ROOT / "configs/models" / f"{model}.yaml", root / model,
                          url=f"ws://127.0.0.1:{server.socket.getsockname()[1]}",
                          actions=native if model == "tau0_simulator" else None,
                          server_artifacts=str(server_dir), artifact_root=server_dir, timeout=10)
                result = read_json(out / "result.json")
                assert result["status"] == "completed" and result["synthetic"]
                assert result["future_videos"]
            finally:
                server.shutdown()
                thread.join(timeout=3)
    write_json(root / "validation.json", {"model_inference_performed": False,
               "checked": ["4 official wire formats", "input snapshots", "raw replies", "action plots", "video collection", "HTML reports"]})
    print(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    smoke(p.parse_args().output)
