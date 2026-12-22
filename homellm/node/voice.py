"""Voice mode: lines spoken in a voice cloned from a person's own recording, on demand.

A node with a ``voice:`` section in node.yaml answers ``POST /v1/audio/speech`` (OpenAI's shape: model, input, voice;
a WAV back) and ``GET /v1/audio/voices`` (each voice's name and its recording's hash, never the recording) on its own
port. The first request starts the voice model's server (voice_server.py: Chatterbox Turbo, Resemble AI, MIT, which
marks every line it speaks with an inaudible PerTh watermark) in the environment Chatterbox is installed in; later
requests reuse it; after ``idle_seconds`` with no request it stops and gives its memory back. It runs beside the
language model: Chatterbox Turbo holds a few GB of the GPU, where FLUX needs the whole card (images.py).

A voice is ``<voices_dir>/<name>.wav``: 10 to 20 seconds of one person speaking plainly, put there by that person or
with their consent. The folder is the owner's (mode 700), and the node only ever tells a recording's hash.

    voice:
      python: /home/gaurav/voice/.venv/bin/python     # the environment Chatterbox is installed in
      voices_dir: /home/gaurav/voice/voices
      port: 1239               # the voice server listens on 127.0.0.1 only; the node forwards to it
      device: cuda             # or cpu
      threads: 2
      idle_seconds: 300
      memory_max: 6G
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

UNIT = "homellm-voice"
SERVER = Path(__file__).with_name("voice_server.py")
NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,40}$")


class VoiceError(RuntimeError):
    def __init__(self, msg: str, status: int = 503):
        super().__init__(msg)
        self.status = status


class VoiceServer:
    def __init__(self, cfg: dict[str, Any], event: Callable[[str, str], None]):
        self.cfg = cfg
        self.event = event
        self.lock = threading.Lock()   # one line at a time: the model speaks one
        self.active = False
        self.last_used = 0.0
        self.idle = int(cfg.get("idle_seconds", 300))
        self._hashes: dict[str, tuple[int, str]] = {}
        threading.Thread(target=self._idle_loop, daemon=True, name="voice-idle").start()

    # ---- configuration ----------------------------------------------------------------------------------------
    def port(self) -> int:
        return int(self.cfg.get("port", 1239))

    def folder(self) -> Path:
        return Path(self.cfg.get("voices_dir") or "")

    def missing(self) -> list[str]:
        out = [k for k in ("python", "voices_dir") if not self.cfg.get(k)]
        out += [str(self.cfg[k]) for k in ("python", "voices_dir")
                if self.cfg.get(k) and not Path(self.cfg[k]).exists()]
        if not shutil.which("systemd-run"):
            out.append("systemd-run")
        return out

    def command(self) -> list[str]:
        c = self.cfg
        return [str(c["python"]), str(SERVER), "--port", str(self.port()), "--voices", str(self.folder()),
                "--device", str(c.get("device", "cuda")), "--threads", str(c.get("threads", 2))]

    def voices(self) -> list[dict[str, str]]:
        """Each voice's name and the hash of its recording (so a caller knows when the voice changed)."""
        out = []
        for p in sorted(self.folder().glob("*.wav")) if self.cfg.get("voices_dir") else []:
            if not NAME.match(p.stem):
                continue
            mtime = p.stat().st_mtime_ns
            if self._hashes.get(p.stem, (None,))[0] != mtime:
                self._hashes[p.stem] = (mtime, hashlib.sha256(p.read_bytes()).hexdigest()[:16])
            out.append({"name": p.stem, "sha256": self._hashes[p.stem][1]})
        return out

    # ---- the voice server -------------------------------------------------------------------------------------
    def _unit_active(self) -> bool:
        r = subprocess.run(["systemctl", "--user", "is-active", UNIT], capture_output=True, text=True)
        return r.stdout.strip() in ("active", "activating")

    def _ready(self) -> bool:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port()}/health", timeout=3) as r:  # noqa: S310
                return r.status == 200
        except (urllib.error.URLError, OSError, TimeoutError):
            return False

    def _start(self) -> None:
        if self._unit_active() and self._ready():
            return
        lacking = self.missing()
        if lacking:
            raise VoiceError(f"voice mode is not set up: {', '.join(lacking)}")
        self.event("info", "voice mode: loading the voice model")
        subprocess.run(["systemctl", "--user", "stop", UNIT], capture_output=True, timeout=60)
        subprocess.run(["systemctl", "--user", "reset-failed", UNIT], capture_output=True, timeout=10)
        run = ["systemd-run", "--user", f"--unit={UNIT}", "--collect", "--quiet", "-p", "Restart=no",
               "--setenv=HF_HUB_OFFLINE=1"]   # the weights are on disk; no download at every start
        if self.cfg.get("memory_max"):
            run += ["-p", f"MemoryMax={self.cfg['memory_max']}"]
        r = subprocess.run(run + self.command(), capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            raise VoiceError(f"systemd-run failed: {r.stderr[-400:]}")
        deadline = time.time() + 300
        while time.time() < deadline:
            if self._ready():
                self.active = True
                self.event("info", "voice mode: the voice model is up")
                return
            if not self._unit_active():
                break
            time.sleep(2)
        self.stop()
        raise VoiceError("the voice server did not come up")

    def stop(self) -> None:
        subprocess.run(["systemctl", "--user", "stop", UNIT], capture_output=True, timeout=60)
        subprocess.run(["systemctl", "--user", "reset-failed", UNIT], capture_output=True, timeout=10)
        if self.active:
            self.active = False
            self.event("info", "voice mode: done, the voice model's memory is free")

    def speak(self, body: dict[str, Any]) -> tuple[bytes, str]:
        """The WAV of ``body["input"]`` in the voice ``body["voice"]``, and that voice's recording hash."""
        text, name = str(body.get("input") or "").strip(), str(body.get("voice") or "")
        if not text:
            raise VoiceError("input is empty", 400)
        known = {v["name"]: v["sha256"] for v in self.voices()}
        if name not in known:
            raise VoiceError(f"no voice named {name!r} (voices: {', '.join(sorted(known)) or 'none'})", 404)
        with self.lock:
            self.last_used = time.time()
            self._start()
            req = urllib.request.Request(f"http://127.0.0.1:{self.port()}/speak", method="POST",
                                         data=json.dumps({"text": text, "voice": name}).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=600) as r:  # noqa: S310 - the local voice server
                    return r.read(), known[name]
            except urllib.error.HTTPError as e:
                said = e.read().decode("utf-8", "replace")[:300]
                raise VoiceError(f"the voice server answered HTTP {e.code}: {said}",
                                 e.code if e.code in (400, 404) else 503) from e
            except (urllib.error.URLError, OSError, TimeoutError) as e:
                raise VoiceError(f"the voice server failed: {e}") from e
            finally:
                self.last_used = time.time()

    def _idle_loop(self) -> None:
        while True:
            time.sleep(15)
            if self.active and not self.lock.locked() and time.time() - self.last_used > self.idle:
                with self.lock:
                    if self.active and time.time() - self.last_used > self.idle:
                        self.stop()
