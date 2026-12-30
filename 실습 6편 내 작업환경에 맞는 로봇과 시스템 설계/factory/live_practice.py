"""Learner controls for a running Kit application (import after app creation)."""
import os


def require_stream_host(parser=None):
    host = os.environ.get("ISAACSIM_HOST", "")
    if not host.strip() or host != host.strip():
        message = (
            "렌더링 터미널에서 ISAACSIM_HOST를 설정하세요. "
            "같은 PC에서 볼 때는 export ISAACSIM_HOST=127.0.0.1, "
            'Brev에서는 export ISAACSIM_HOST="$(curl -4fsS https://api.ipify.org)" '
            "실행 후 주소를 확인하세요."
        )
        if parser is not None:
            parser.error(message)
        raise ValueError(message)
    return host


def stream_arguments(enabled):
    if not enabled: return []
    host = require_stream_host()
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
                    self.start=ui.Button("Start",clicked_fn=self.resume)
                ui.Label("Observe while running. Change conditions between runs.")
                self.finish=ui.Button("Finish / Close",clicked_fn=self.close)
                self.finish.enabled=False
    def resume(self):
        self.started=True
        self.start.enabled=False
    def close(self): self.closed=True
    def gate(self, render, text="Running"):
        self.label.text=text
        while self.app.is_running() and not self.started: render()
        if not self.app.is_running(): raise InterruptedError("Simulator closed")
    def hold(self, render):
        self.label.text="Completed. Inspect the result, then Finish / Close."
        self.finish.enabled=True
        while self.app.is_running() and not self.closed: render()
