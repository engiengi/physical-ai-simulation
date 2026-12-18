"""Fixed-pose paired repeats and action-prefix execution for the G1 study."""
import math
import time
from pathlib import Path


def repeated_recipe(original, repeats=5, seed_start=52000):
    if len(original['trials']) != 6 or repeats < 1:
        raise ValueError('Expected the six fixed course poses and positive repeats')
    rows = []
    # Interleave poses so each repetition covers the full original pose set.
    for repeat in range(repeats):
        for pose, source in enumerate(original['trials']):
            rows.append(dict(source, seed=seed_start + repeat * 6 + pose,
                             pose_id=pose, repeat_id=repeat,
                             original_pose_seed=source['seed']))
    return {'purpose': 'Paired new policy seeds at the six fixed course holdout poses',
            'trials': rows}


def action_prefix(actions, horizon):
    if horizon not in (10, 50) or len(actions) != 50:
        raise ValueError('Expected a 50-action prediction and execution horizon 10 or 50')
    import numpy as np
    array = np.asarray(actions)
    if array.shape != (50, 50) or not np.isfinite(array).all():
        raise ValueError('Invalid policy action chunk')
    return actions[:horizon]


def wilson(successes, count):
    if count <= 0 or not 0 <= successes <= count:
        raise ValueError('Invalid binomial counts')
    z = 1.959963984540054
    p = successes / count
    d = 1 + z*z/count
    center = (p + z*z/(2*count)) / d
    radius = z * math.sqrt(p*(1-p)/count + z*z/(4*count*count)) / d
    return [max(0., center-radius), min(1., center+radius)]


def paired_effect(left, right):
    """Exact paired binary comparison; descriptive CI is stratified by fixed pose."""
    if left.keys() != right.keys() or not left:
        raise ValueError('Paired trial identities differ')
    gains = sum(not left[k] and right[k] for k in left)
    losses = sum(left[k] and not right[k] for k in left)
    discordant = gains + losses
    p = min(1., 2 * sum(math.comb(discordant, i)
                        for i in range(min(gains, losses)+1)) / 2**discordant) if discordant else 1.
    return {'pairs': len(left), 'improved': gains, 'regressed': losses,
            'both_success': sum(left[k] and right[k] for k in left),
            'both_failure': sum(not left[k] and not right[k] for k in left),
            'success_difference': (gains-losses)/len(left),
            'mcnemar_exact_two_sided_p': p,
            'p_is_exploratory_unadjusted': True}


class VideoRecorder:
    """Stream all rendered frames to MP4; policy inputs are saved losslessly separately."""
    def __init__(self, output, emit, fps=20):
        import cv2
        self.cv2 = cv2
        self.path = Path(output) / 'rollout_raw.mp4'
        self.emit = emit
        self.fps = fps
        self.writer = None
        self.count = 0
        self.wait_seconds = 0.
        if self.path.exists():
            raise FileExistsError(self.path)

    def save(self, camera, unused_path):
        import numpy as np
        started = time.perf_counter()
        rgba = np.asarray(camera.get_rgba())
        if rgba.ndim != 3 or rgba.shape[-1] != 4:
            raise RuntimeError('Recording camera is unavailable')
        height, width = rgba.shape[:2]
        if self.writer is None:
            self.writer = self.cv2.VideoWriter(str(self.path),
                self.cv2.VideoWriter_fourcc(*'mp4v'), self.fps, (width, height))
            if not self.writer.isOpened():
                raise RuntimeError('MP4 encoder is unavailable')
            self.shape = (height, width)
        if self.shape != (height, width):
            raise RuntimeError('Recording resolution changed')
        self.writer.write(np.ascontiguousarray(rgba[..., :3][..., ::-1], dtype=np.uint8))
        self.emit('recording_video_frame', video=self.path.name, frame=self.count,
                  video_time_s=self.count/self.fps)
        self.count += 1
        self.wait_seconds += time.perf_counter()-started

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
