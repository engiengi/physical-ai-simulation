
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Instrumentation of the official posttrain TTC calls, without replacing its selection algorithm."""
from pathlib import Path
import numpy as np
import yaml
from wam.common.io import read_json, write_json
from wam.common.metrics import candidate_diversity


def validate_ttc_config(path, require_assets=True):
    cfg = yaml.safe_load(Path(path).read_text())
    if (cfg.get("action_dim"), cfg.get("action_space"), cfg.get("action_type"), cfg.get("dual_arm")) != (7, "joint", "absolute", False):
        raise ValueError("Official TTC wrapper requires taco_play absolute joint7 post-trained checkpoints; dual-arm pretrained weights are incompatible")
    if not str(cfg.get("pipeline_class_path", "")).endswith("textimage2video_ttc.py"):
        raise ValueError("Official TTC pipeline required")
    if cfg["diffusion_model"]["config"]["action_in_dim"] != 7 or cfg["sim_diffusion_model"]["config"]["act_cond_in_dim"] != 7:
        raise ValueError("VAM and Simulator must both be post-trained for 7 channels")
    if require_assets:
        paths = [cfg["diffusion_model"]["model_path"], cfg["sim_diffusion_model"]["model_path"],
                 cfg["statistics_file"], cfg.get("sim_statistics_file", cfg["statistics_file"]),
                 cfg["vae_path"], cfg["text_encoder"]["checkpoint_path"], cfg["text_encoder"]["tokenizer_path"]]
        for item in paths:
            if not Path(item).is_absolute() or not Path(item).exists():
                raise ValueError(f"TTC needs explicit existing absolute asset paths: {item}")
        for key in ("diffusion_model", "sim_diffusion_model"):
            folder = Path(cfg[key]["model_path"])
            if not any(folder.glob("*.bin")) and not any(folder.glob("*.safetensors")):
                raise ValueError(f"No post-trained weight shards in {folder}")
        stats = read_json(cfg["statistics_file"])
        if len(stats["action"]["mean"]) != 7 or len(stats["state"]["mean"]) != 7:
            raise ValueError("TTC statistics must match joint7")
    return cfg


def cpu_array(value):
    return value.detach().float().cpu().numpy().copy() if hasattr(value, "detach") else np.asarray(value).copy()


class TTCRecorder:
    def __init__(self, policy, folder):
        self.policy, self.folder = policy, Path(folder)
        self.proposals, self.simulations = [], []
        self.original_vam, self.original_sim = policy.pipeline.infer, policy.sim_pipeline.infer

    def __enter__(self):
        def vam(*args, **kwargs):
            result = self.original_vam(*args, **kwargs)
            normalized = cpu_array(result["action"])
            native = normalized * cpu_array(self.policy.act_std) + cpu_array(self.policy.act_mean)
            self.proposals.append({"actions": native, "rcs": cpu_array(result["rcs"]).reshape(-1) if "rcs" in result else None,
                                   "refinement": "latent" in kwargs})
            return result
        def sim(*args, **kwargs):
            result = self.original_sim(*args, **kwargs)
            self.simulations.append({"progress": cpu_array(result[1])[..., 0], "latents": result[0].detach().cpu(),
                                     "candidate_count": int(kwargs["actions"].shape[0])})
            return result
        self.policy.pipeline.infer, self.policy.sim_pipeline.infer = vam, sim
        return self

    def __exit__(self, *args):
        self.policy.pipeline.infer, self.policy.sim_pipeline.infer = self.original_vam, self.original_sim

    def save(self, final_actions, decode_futures=False, views=2):
        from wam.common.video_utils import write_video
        records, matches = [], []
        for phase, proposal in enumerate(self.proposals):
            for i, values in enumerate(proposal["actions"]):
                name = f"phase_{phase}_candidate_{i:02}"
                folder = self.folder / name
                folder.mkdir(parents=True)
                np.save(folder / "actions.npy", values)
                n = min(len(values), len(final_actions))
                if np.allclose(values[:n], final_actions[:n], atol=1e-5):
                    matches.append(name)
                records.append({"id": name, "path": f"{name}/actions.npy", "origin": "official_ttc",
                                "rcs": float(proposal["rcs"][i]) if proposal["rcs"] is not None else None,
                                "refinement": proposal["refinement"], "simulator_max_progress": None, "future_videos": []})
        for si, simulation in enumerate(self.simulations):
            np.save(self.folder / f"simulator_{si}_progress.npy", simulation["progress"])
            for i in range(simulation["candidate_count"]):
                record = records[i]  # official TTC simulates initial proposals, not re-proposals
                record["simulator_max_progress"] = float(simulation["progress"][i].max())
                if decode_futures:
                    for view in range(views):
                        latent = simulation["latents"][i * views + view].to(self.policy.device, dtype=self.policy.dtype)
                        decoded = self.policy.vae.decode([latent])[0]
                        frames = np.clip((cpu_array(decoded).transpose(1, 2, 3, 0)+1)*127.5, 0, 255).astype(np.uint8)
                        rel = f"{record['id']}/future_view_{view}.mp4"
                        write_video(self.folder / rel, frames, 30 * (self.policy.chunk-1)/(self.policy.action_chunk-1))
                        record["future_videos"].append(rel)
        info = {"layout": "taco_absolute_joint6_gripper7", "candidates": records,
                "final_action_matches": matches, "selection_gain": None,
                "criterion": "Official TTC unchanged: RCS selects action; simulator max reward sets horizon and negative reward triggers re-proposal. Not argmax-progress selection."}
        write_json(self.folder / "candidates.json", info)
        if self.proposals:
            write_json(self.folder / "candidate_diversity.json", candidate_diversity(self.proposals[0]["actions"],
                       info["layout"], cpu_array(self.policy.act_std).reshape(-1)))
        import html
        cards = []
        for row in records:
            videos = ''.join(f'<video width="320" controls src="{html.escape(v)}"></video>' for v in row["future_videos"])
            cards.append(f'<section><h3>{row["id"]}</h3><p>RCS={row["rcs"]}, simulator max progress={row["simulator_max_progress"]}</p>{videos}</section>')
        (self.folder / "ttc_comparison.html").write_text('<!doctype html><meta charset="utf-8"><h1>Official TTC trace</h1>'
             + f'<p>{html.escape(info["criterion"])}</p><p>Returned action matches: {matches}</p>' + ''.join(cards))
        return info
