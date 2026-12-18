
# Direct-file execution and editable installs share one project root.
from pathlib import Path as _WamPath
import sys as _wam_sys
_wam_root = next(p for p in _WamPath(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "configs").is_dir())
_wam_sys.path.insert(0, str(_wam_root / "src"))
"""Official openpi msgpack and OpenWAM JSON wire protocols, without torch."""
import json
import inspect

import msgpack
import numpy as np


def pack_array(x):
    if isinstance(x, (np.ndarray, np.generic)):
        if x.dtype.kind not in "biuf":
            raise ValueError(f"Unsupported dtype {x.dtype}")
        if isinstance(x, np.ndarray):
            return {b"__ndarray__": True, b"data": x.tobytes(), b"dtype": x.dtype.str, b"shape": x.shape}
        return {b"__npgeneric__": True, b"data": x.item(), b"dtype": x.dtype.str}
    raise TypeError(type(x).__name__)


def unpack_array(x):
    if b"__ndarray__" in x:
        dt = np.dtype(x[b"dtype"])
        if dt.kind not in "biuf":
            raise ValueError("Unsupported wire array dtype")
        return np.frombuffer(x[b"data"], dtype=dt).reshape(x[b"shape"]).copy()
    if b"__npgeneric__" in x:
        dt = np.dtype(x[b"dtype"])
        if dt.kind not in "biuf":
            raise ValueError("Unsupported wire scalar dtype")
        return dt.type(x[b"data"])
    return x


def pack(value):
    return msgpack.packb(value, default=pack_array)


def unpack(value):
    return msgpack.unpackb(value, object_hook=unpack_array)


class PolicyClient:
    def __init__(self, url, protocol, timeout=600, api_key=None):
        self.url, self.protocol, self.timeout = url, protocol, timeout
        self.api_key = api_key
        self.ws = None
        self.metadata = {}

    def __enter__(self):
        from websockets.sync.client import connect
        headers = {"Authorization": f"Api-Key {self.api_key}"} if self.api_key else None
        # Tau pins websockets14.1; sync keepalive/proxy options were added later.
        # Unknown kwargs in14.1 are passed to socket.create_connection and fail.
        options = {name: None for name in ("ping_interval", "proxy")
                   if name in inspect.signature(connect).parameters}
        self.ws = connect(self.url, open_timeout=15, max_size=256 * 1024 * 1024,
                          compression=None, additional_headers=headers, **options)
        try:
            if self.protocol != "openwam":
                self.metadata = self._recv()
            else:
                self.metadata = self.request({"type": "ping"})
        except Exception:
            self.ws.close()
            raise
        return self

    def _recv(self, reset_ack=False):
        raw = self.ws.recv(timeout=self.timeout)
        if self.protocol == "openwam":
            data = json.loads(raw)
            if data.get("type") == "error":
                raise RuntimeError(f"OpenWAM: {data.get('code')}: {data.get('message')}")
            return data
        if isinstance(raw, str):
            if reset_ack and self.protocol == "dreamzero" and raw == "reset successful":
                return {"status": raw}
            raise RuntimeError(f"Upstream inference failed: {raw}")
        return unpack(raw)

    def request(self, payload):
        # Never replay ambiguous inference requests after a timeout.
        self.ws.send(json.dumps(payload, allow_nan=False) if self.protocol == "openwam" else pack(payload))
        return self._recv(reset_ack=payload.get("endpoint") == "reset")

    def infer(self, payload):
        if self.protocol == "dreamzero":
            payload = {**payload, "endpoint": "infer"}
        elif self.protocol == "openwam":
            payload = {**payload, "type": "obs"}
        return self.request(payload)

    def reset(self):
        if self.protocol == "dreamzero":
            return self.request({"endpoint": "reset"})
        if self.protocol == "openwam":
            return self.request({"type": "reset"})
        # Tau uses <reset> in each independent inference prompt.

    def __exit__(self, *args):
        if self.ws:
            self.ws.close()
