"""Replay identical saved RGB inputs to compare prompt revisions."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse,base64,hashlib,json,urllib.request
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--images',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--server',default='http://127.0.0.1:18768')
    p.add_argument('--limit',type=int,default=6);a=p.parse_args();a.images=latest_output(a.images)
    if not 1<=a.limit<=30:p.error('limit must be 1..30')
    paths=sorted(path for path in a.images.rglob('*.png') if not path.stem.endswith('_raw'))[:a.limit]
    if not paths:raise ValueError('No PNG inputs found')
    a.output=new_output(a.output,directory=False)
    with a.output.open('w') as f:
        for path in paths:
            raw=path.read_bytes();sha=hashlib.sha256(raw).hexdigest()
            req=urllib.request.Request(a.server+'/inspect',json.dumps({'png_base64':base64.b64encode(raw).decode()}).encode(),{'Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=180) as response:result=json.load(response)
            if result['image_sha256']!=sha:raise ValueError('Returned image hash does not match input')
            row=dict(image=str(path),image_sha256=sha,response=result)
            f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
            print(json.dumps(row,ensure_ascii=False))

if __name__=='__main__':main()
