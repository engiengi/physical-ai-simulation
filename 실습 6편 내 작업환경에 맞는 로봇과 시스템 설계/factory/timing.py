"""Aggregate wall-clock component costs; no per-step file writes."""
import time
from contextlib import contextmanager
from collections import defaultdict


class ComponentTiming:
    def __init__(self):
        self.seconds=defaultdict(float);self.calls=defaultdict(int);self.start=time.perf_counter()

    @contextmanager
    def section(self,name):
        start=time.perf_counter()
        try:yield
        finally:
            self.seconds[name]+=time.perf_counter()-start;self.calls[name]+=1

    def summary(self):
        return {'wall_s':time.perf_counter()-self.start,'component_s':dict(self.seconds),
                'calls':dict(self.calls),'accounted_s':sum(self.seconds.values())}
