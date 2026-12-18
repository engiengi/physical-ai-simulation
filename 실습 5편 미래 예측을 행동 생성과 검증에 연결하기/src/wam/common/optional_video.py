class NoVideo:
    frames=0
    def write(self, frame): pass
    def close(self): pass

def video(enabled, *args, **kwargs):
    if not enabled: return NoVideo()
    from wam.common.stream_video import StreamVideo
    return StreamVideo(*args, **kwargs)
