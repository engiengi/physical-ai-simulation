"""Read real converted data using unmodified NVIDIA episode and step loaders."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    from isaaclab_arena_gr00t.embodiments.g1.g1_sim_wbc_data_config import unitree_g1_sim_wbc_config as cfg
    from gr00t.data.types import EmbodimentTag
    from gr00t.data.stats import generate_stats,generate_rel_stats
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset,extract_step_data
    from PIL import Image
    manifest=json.loads((a.data/'manifest.json').read_text())
    provenance=json.loads((a.data/'provenance.json').read_text())
    source=Path(manifest['source']);samples={}
    for line in (source/'samples.jsonl').open():
        r=json.loads(line);samples[(r['episode'],r['step'])]=r
    reports=[]
    for split in ('train','heldout'):
        folder=a.data/split
        if not folder.exists():continue
        generate_stats(folder);generate_rel_stats(folder,EmbodimentTag.NEW_EMBODIMENT)
        ds=ShardedSingleStepDataset(folder,EmbodimentTag.NEW_EMBODIMENT,cfg,
            shard_size=32,episode_sampling_rate=1.,allow_padding=False)
        if any(ds.get_effective_episode_length(i)!=1 for i in range(len(ds.episode_loader))):
            raise ValueError('Storage placeholder frames became training origins')
        selected=[r for r in provenance if r['split']==split]
        indices=sorted(set([0,len(selected)//2,len(selected)-1]))
        for i in indices:
            loaded=ds.episode_loader[i]
            point=extract_step_data(loaded,0,cfg,EmbodimentTag.NEW_EMBODIMENT,False)
            src=samples[(selected[i]['source_episode'],selected[i]['source_step'])]
            rgb=np.asarray(Image.open(source/src['image']).convert('RGB'))
            diff=int(np.abs(np.asarray(point.images['ego_view'][0]).astype(int)-rgb.astype(int)).max())
            if diff:raise ValueError('Lossless RGB decoder mismatch')
            if any(x.shape[0]!=50 for x in point.actions.values()):raise ValueError('Invalid action horizon')
            if any(x.shape[0]!=1 for x in point.states.values()):raise ValueError('Invalid state horizon')
            reports.append(dict(split=split,clip=i,rgb_max_abs_diff=diff,state_dim=sum(x.shape[1] for x in point.states.values()),
                action_dim=sum(x.shape[1] for x in point.actions.values()),action_horizon=50))
    a.output.write_text(json.dumps(dict(status='passed',official_loader=True,probes=reports,
        eligible_training_origins='exactly index zero per 50-frame clip',source_split=manifest['source_split']),indent=2))


if __name__=='__main__':main()
