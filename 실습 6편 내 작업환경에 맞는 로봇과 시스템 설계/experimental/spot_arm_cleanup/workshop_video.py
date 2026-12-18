"""Record with the simulator's existing OpenCV codec; no codec installation."""
import numpy as np


class VideoWriter:
    def __init__(self, path, fps=25):
        self.path = str(path); self.fps = fps; self.writer = None; self.shape = None

    def append_data(self, rgb):
        import cv2
        rgb = np.asarray(rgb, dtype=np.uint8)
        height, width = rgb.shape[:2]
        if self.writer is None:
            self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*'mp4v'), self.fps, (width, height))
            if not self.writer.isOpened():
                raise RuntimeError('OpenCV MP4 encoder is unavailable; use GUI recording without --record-video')
            self.shape = (height, width)
        if rgb.shape[:2] != self.shape:
            raise ValueError('Video frame dimensions changed')
        self.writer.write(cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2BGR))

    def close(self):
        if self.writer is not None:
            self.writer.release()
