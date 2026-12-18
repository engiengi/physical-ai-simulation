"""Run a different official photograph with the cookbook trajectory output format."""
from pathlib import Path
import sys, json, hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from embodied_reasoning.rynnbrain.runner import run_rynnbrain

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True)
    p.add_argument('--model-path',required=True)
    p.add_argument('--image',default='data/official/rynnbrain/affordance.png')
    p.add_argument('--instruction',default='Open the left cabinet door')
    a=p.parse_args()
    import os
    os.chdir(ROOT)
    result=run_rynnbrain(task='trajectory_image',
        vision_path=ROOT/a.image,
        instruction=a.instruction,
        prompt_override=a.instruction+'\nPredict a trajectory comprising up to 10 key points. Return coordinates in the format <trajectory> (x1, y1), (x2, y2), ... </trajectory> with all values normalized to the [0, 1000] range.',
        model_path=a.model_path,output_dir=a.output)
    # Explicit local snapshots take precedence over repository download manifests.
    saved=Path(a.output)/'result.json'
    payload=json.loads(saved.read_text())
    revision=Path(a.model_path).resolve().name
    if len(revision)==40 and all(c in '0123456789abcdef' for c in revision):
        payload['run']['model_revision']=revision
    payload['input_provenance']={'image':a.image,'sha256':hashlib.sha256((ROOT/a.image).read_bytes()).hexdigest(),
                                 'instruction':a.instruction,'checkpoint_path':a.model_path}
    saved.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    print(result.raw_output)
