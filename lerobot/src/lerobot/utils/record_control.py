"""Local IPC control for interactive dataset recording."""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
import time
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class RecordControlServer:
    """Unix-socket command channel shared by UI/Agent and ``lerobot-record``."""

    def __init__(self, socket_path: str | None):
        self.socket_path = Path(socket_path) if socket_path else None
        self._server: socket.socket | None = None
        self._client: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._send_lock = threading.Lock()
        self._ready = threading.Event()
        self._start_episode = threading.Event()
        self._end_episode = threading.Event()
        self._rerecord_episode = threading.Event()
        self._stop_recording = threading.Event()
        self._last_preview_at = 0.0
        self._last_hardware_health_at = 0.0

    @property
    def enabled(self) -> bool:
        return self.socket_path is not None

    @property
    def stop_requested(self) -> bool:
        return self._stop_recording.is_set()

    @property
    def has_client(self) -> bool:
        return self._client is not None

    def start(self) -> None:
        if not self.enabled:
            return
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.socket_path.unlink()
        except FileNotFoundError:
            pass
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server.bind(str(self.socket_path))
        self._server.listen(1)
        self._server.settimeout(0.2)
        self._thread = threading.Thread(target=self._run, name="lerobot-record-control", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while self._server is not None:
            try:
                client, _ = self._server.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            self._client = client
            client.settimeout(0.05)
            if self._ready.is_set():
                self.send_status("ready")
            with client:
                buffer = b""
                while self._server is not None:
                    try:
                        chunk = client.recv(4096)
                    except socket.timeout:
                        continue
                    except OSError:
                        break
                    if not chunk:
                        break
                    buffer += chunk
                    while b"\n" in buffer:
                        raw, buffer = buffer.split(b"\n", 1)
                        try:
                            command = json.loads(raw.decode("utf-8"))
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            self.send_status("error", "invalid_command")
                            continue
                        self.handle_command(command.get("command"))
            self._client = None

    def handle_command(self, command: str | None) -> bool:
        if command == "start_episode":
            self._start_episode.set()
        elif command == "end_episode":
            self._end_episode.set()
        elif command == "rerecord_episode":
            self._rerecord_episode.set()
            self._end_episode.set()
        elif command == "stop_recording":
            self._stop_recording.set()
            self._end_episode.set()
        else:
            self.send_status("error", "unknown_command")
            return False
        return True

    def send_status(self, status: str, message: str | None = None, **extra) -> None:
        if self._client is None:
            return
        payload = {"status": status, **extra}
        if message:
            payload["message"] = message
        try:
            with self._send_lock:
                self._client.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        except OSError:
            pass

    def announce_ready(self) -> None:
        self._ready.set()
        self.send_status("ready")

    def wait_for_start(self, events: dict, on_wait=None) -> bool:
        if not self.enabled:
            return not events["stop_recording"]
        while not events["stop_recording"] and not self._stop_recording.is_set():
            if events.get("start_episode"):
                events["start_episode"] = False
                return True
            if self._start_episode.wait(0.05):
                self._start_episode.clear()
                return True
            if on_wait is not None:
                on_wait()
        events["stop_recording"] = True
        return False

    def apply_to_events(self, events: dict) -> None:
        if self._stop_recording.is_set():
            events["stop_recording"] = True
        if self._end_episode.is_set():
            events["exit_early"] = True
        if self._rerecord_episode.is_set():
            events["rerecord_episode"] = True

    def begin_episode(self) -> None:
        self._end_episode.clear()
        self._rerecord_episode.clear()
        self.send_status("recording")

    def publish_observation(self, observation: dict, max_fps: float = 10.0) -> None:
        if not self.enabled or self._client is None:
            return
        now = time.monotonic()
        if now - self._last_preview_at < 1.0 / max_fps:
            return
        self._last_preview_at = now
        joints = {}
        cameras = {}
        for key, value in observation.items():
            if value is None:
                continue
            if isinstance(value, (float, int, np.integer, np.floating)) and str(key).endswith(".pos"):
                joints[str(key)] = float(value)
            elif isinstance(value, np.ndarray) and value.ndim == 3:
                frame = value
                if frame.shape[0] in (1, 3, 4) and frame.shape[-1] not in (1, 3, 4):
                    frame = np.transpose(frame, (1, 2, 0))
                if frame.shape[-1] != 3:
                    continue
                if np.issubdtype(frame.dtype, np.floating):
                    frame = (frame * 255.0).clip(0, 255).astype(np.uint8)
                else:
                    frame = frame.astype(np.uint8, copy=False)
                ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    import base64

                    cameras[str(key)] = base64.b64encode(encoded).decode("ascii")
        self.send_status("preview", type="preview", timestamp=time.time(), joints=joints, cameras=cameras)

    def finish_episode(self, rerecord: bool = False) -> None:
        self.send_status("ready" if rerecord else "episode_saved")

    def publish_hardware_health(self, health: dict, max_fps: float = 2.0) -> None:
        """Publish bounded runtime link health without sending it every control frame."""
        if not self.enabled or self._client is None:
            return
        now = time.monotonic()
        if now - self._last_hardware_health_at < 1.0 / max_fps:
            return
        self._last_hardware_health_at = now
        self.send_status("hardware_health", type="lerobot.hardware.updated", health=health, timestamp=time.time())

    def publish_hardware_error(self, error: Exception, health: dict | None = None) -> None:
        """Publish a structured hardware fault before the recorder exits or rerecords."""
        self.send_status(
            "hardware_error",
            type="lerobot.hardware.error",
            code=getattr(error, "code", "HARDWARE_CONNECTION_FAILED"),
            message=str(error),
            recovered=bool(getattr(error, "hardware_recovery_required", False)),
            health=health or getattr(error, "hardware_health", {}) or {},
            timestamp=time.time(),
        )

    def close(self) -> None:
        if self._server is None:
            return
        server = self._server
        self._server = None
        try:
            server.close()
        except OSError:
            pass
        if self._thread:
            self._thread.join(timeout=1)
        try:
            self.socket_path.unlink()
        except (FileNotFoundError, OSError):
            pass


def send_record_control(socket_path: str, command: str) -> None:
    """Send one command to a running recorder, useful for CLI/Agent callers."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(2)
        client.connect(socket_path)
        client.sendall((json.dumps({"command": command}) + "\n").encode("utf-8"))
