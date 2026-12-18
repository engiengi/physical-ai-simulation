"""Learner controls for a running Kit application (import after app creation)."""
import os

def stream_arguments(enabled):
    if not enabled: return []
    host=os.environ.get("ISAACSIM_HOST")
    if not host: raise ValueError("Set ISAACSIM_HOST to the server public IP before --livestream")
    return [f"--/exts/omni.kit.livestream.app/primaryStream/publicIp={host}",
            "--/exts/omni.kit.livestream.app/primaryStream/signalPort=49100",
            "--/exts/omni.kit.livestream.app/primaryStream/streamPort=47998",
            "--/exts/omni.services.livestream.session/quitOnSessionEnded=false"]

class LivePractice:
    def __init__(self, app, title):
        import omni.ui as ui
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension("omni.kit.livestream.app")
        self.app=app; self.started=False; self.closed=False
        self.window=ui.Window(title,width=400,height=150)
        with self.window.frame:
            with ui.VStack():
                self.label=ui.Label("Ready. Inspect the scene, then Start.")
                with ui.HStack():
                    ui.Button("Start",clicked_fn=self.resume)
                self.finish=ui.Button("Finish / Close",clicked_fn=self.close)
                self.finish.enabled=False
    def resume(self): self.started=True
    def close(self): self.closed=True
    def gate(self, render, text="Running"):
        self.label.text=text
        while self.app.is_running() and not self.started: render()
        if not self.app.is_running(): raise InterruptedError("Simulator closed")
    def hold(self, render):
        self.label.text="Completed. Inspect the result, then Finish / Close."
        self.finish.enabled=True
        while self.app.is_running() and not self.closed: render()


def configure_launcher(args):
    args.livestream=1
    args.kit_args=" ".join(stream_arguments(True))

def wait_for_call(call, advance, interval=1/15):
    """Run network inference off-thread; advance held-target physics at wall cadence."""
    from concurrent.futures import ThreadPoolExecutor
    import time
    if interval <= 0:raise ValueError("Positive physics interval required")
    pool=ThreadPoolExecutor(max_workers=1)
    future=pool.submit(call)
    due=time.monotonic()+interval
    try:
        while not future.done():
            remaining=due-time.monotonic()
            if remaining>0:time.sleep(min(.005,remaining));continue
            advance()
            due=max(due+interval,time.monotonic())
        return future.result()
    finally:
        # Network requests have their own timeout; a stopped GUI must not wait
        # for that timeout before preserving the interrupted simulation evidence.
        pool.shutdown(wait=False)
