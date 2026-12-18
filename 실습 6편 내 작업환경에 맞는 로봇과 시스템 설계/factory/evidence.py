import json
import time
from pathlib import Path
from .output_paths import prepare_output_directory

_recordings = {}


def recording_frame(path):
    """Tie inference events to real RGB frames, without changing simulation time."""
    path = Path(path).resolve()
    if path.parent.name not in ('frames', 'patrol_frames') or not path.stem.isdigit():
        return
    evidence = _recordings.get(path.parent.parent)
    if evidence and not evidence.stream.closed:
        evidence.event('recording_frame', channel=path.parent.name,
                       frame=int(path.stem), image=str(path))


class Evidence:
    def __init__(self, output, scope):
        self.output = prepare_output_directory(output)
        self.started = time.monotonic()
        self.scope = scope
        self.stream = (self.output / "events.jsonl").open("w", buffering=1)
        self.sequence = 0
        _recordings[self.output.resolve()] = self
        import hashlib,sys,shutil
        root=Path(__file__).resolve().parents[1]
        sources=list((root/'factory').glob('*.py'))+[Path(sys.argv[0]).resolve()]
        manifest={}
        for source in sources:
            if not source.is_file() or not source.is_relative_to(root):continue
            name=source.relative_to(root);target=self.output/'source_snapshot'/name
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():shutil.copy2(source,target)
            manifest[str(name)]=hashlib.sha256(target.read_bytes()).hexdigest()
        (self.output/'source_manifest.json').write_text(json.dumps({'argv':sys.argv,'sha256':manifest},indent=2))

    def event(self, kind, **values):
        row = dict(event=kind, elapsed_s=time.monotonic() - self.started,
                   event_sequence=self.sequence, **values)
        self.sequence += 1
        self.stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def finish(self, status, **values):
        result = dict(status=status, scope=self.scope, wall_s=time.monotonic() - self.started, **values)
        (self.output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(result, ensure_ascii=False), flush=True)
        self.stream.close()


def save_rgb(camera, path):
    import numpy as np
    from PIL import Image
    rgba = np.asarray(camera.get_rgba())
    if rgba.ndim != 3 or rgba.shape[-1] != 4:
        raise RuntimeError(f"Camera not ready: {rgba.shape}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba[..., :3].astype(np.uint8)).save(path,compress_level=1)
    recording_frame(path)


class FrameRecorder:
    """Bounded asynchronous lossless recording; no dropped or repeated frames."""
    def __init__(self):
        from concurrent.futures import ThreadPoolExecutor
        from collections import deque
        self.pool=ThreadPoolExecutor(max_workers=2,thread_name_prefix='factory-frames')
        self.pending=deque();self.wait_seconds=0.;self.count=0

    def save(self,camera,path):
        import numpy as np
        from PIL import Image
        started=time.perf_counter()
        while len(self.pending)>=8:self.pending.popleft().result()
        self.wait_seconds+=time.perf_counter()-started
        rgba=np.asarray(camera.get_rgba())
        if rgba.ndim!=3 or rgba.shape[-1]!=4:raise RuntimeError(f'Camera not ready: {rgba.shape}')
        rgb=rgba[...,:3].astype(np.uint8,copy=True)
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        self.pending.append(self.pool.submit(lambda:Image.fromarray(rgb).save(path,compress_level=1)))
        recording_frame(path)
        self.count+=1

    def flush(self):
        while self.pending:self.pending.popleft().result()

    def close(self):
        self.flush();self.pool.shutdown()
