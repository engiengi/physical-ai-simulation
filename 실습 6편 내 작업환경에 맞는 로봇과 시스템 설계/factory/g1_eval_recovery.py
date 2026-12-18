"""Bounded retry classification for an Isaac Sim graphics startup crash."""
import json


def retryable_graphics_startup(folder, log_text):
    graphics_crash = ('Segmentation fault' in log_text and
                      ('libnvidia-eglcore' in log_text or 'libcarb.graphics-vulkan' in log_text))
    if not graphics_crash:
        return False
    if (folder/'trials.json').exists() or any(folder.glob('trial_*')):
        return False
    events = folder/'events.jsonl'
    if events.exists():
        try:
            if any(json.loads(line).get('event') == 'study_trial_start'
                   for line in events.read_text().splitlines()):
                return False
        except (ValueError, OSError):
            return False
    return True
