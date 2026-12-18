"""Extract the official Arena workcell with its original nearby rack stock.

The complete downloaded source remains untouched. Local dependencies are copied
from the already installed Arena cache, never from a different checkpoint.
"""
from pathlib import Path
import argparse,hashlib,json,subprocess,os
from pxr import Usd,UsdGeom,Sdf,UsdUtils
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--local-assets', action='store_true', help='Use already copied local official assets; do not call Docker')
args=parser.parse_args()
root=Path(__file__).resolve().parents[1];dest=root/'assets/arena_supply';dest.mkdir(parents=True,exist_ok=True)
remote='/tmp/Assets/Isaac/6.0/Isaac/IsaacLab/'
for source,target in [('Arena/assets/background_library/galileo_locomanip','galileo'),
                      ('Arena/assets/object_library/brown_box','brown_box'),
                      ('Mimic/exhaust_pipe_task/exhaust_pipe_assets/blue_sorting_bin.usd','blue_sorting_bin.usd')]:
    if not (dest/target).exists():
        if args.local_assets:raise FileNotFoundError('Prepare official Arena assets first: '+str(dest/target))
        subprocess.run(['docker','cp','physical-ai-factory-arena:'+remote+source,str(dest/target)],check=True)
source=dest/'galileo/galileo_locomanip.usd';target=dest/'galileo/supply_fixture_stock.usda'
if target.exists():
    print('Preserve existing asset: '+str(target))
    raise SystemExit(0)
# Arena's downloaded cache files are owner-only; Sim runs as a different UID.
for path in dest.rglob('*'):
    if path.stat().st_uid != os.geteuid():continue
    if path.is_file():path.chmod(0o644)
    elif path.is_dir():path.chmod(0o755)
original=Usd.Stage.Open(str(source));stage=Usd.Stage.CreateNew(str(target))
# Several stock prims are internal references to unselected sibling objects.
# Resolve them before extraction, otherwise a shelf can silently lose its stock.
original.SetEditTarget(original.GetSessionLayer())
for prim in list(original.Traverse()):
    if prim.IsInstanceable():prim.SetInstanceable(False)
resolved=original.Flatten()
lab=UsdGeom.Xform.Define(stage,'/Lab');stage.SetDefaultPrim(lab.GetPrim())
selected=['/Lab/Looks','/Lab/TaskAssets']
cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'])
for category in original.GetPrimAtPath('/Lab/BackgroundAssets').GetChildren():
    for prim in category.GetChildren():
        bounds=cache.ComputeWorldBound(prim).ComputeAlignedRange()
        center=np.array(bounds.GetMidpoint())+[4.42,1.408,-.795]
        if np.linalg.norm(center[:2]-[.6,.18])<1.2:selected.append(str(prim.GetPath()))
for path in selected:
    parent=Sdf.Path(path).GetParentPath()
    UsdGeom.Xform.Define(stage,parent)
    Sdf.CopySpec(resolved,path,stage.GetRootLayer(),path)
UsdUtils.ModifyAssetPaths(stage.GetRootLayer(),lambda path:os.path.relpath(path,target.parent) if path.startswith(str(root)+'/') else path)
stage.GetRootLayer().Save()
manifest={'source':'official Arena cached galileo_locomanip.usd','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
          'selected_prims':selected,'fixture_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
          'geometry_modified':False,'purpose':'training-relative shelf/table/stock in the warehouse; no robot or object actions'}
(dest/'supply_fixture_manifest.json').write_text(json.dumps(manifest,indent=2))
print(target)
