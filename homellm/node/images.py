"""Image mode: the GPU draws pictures on demand, then goes back to the language model.

A node with an ``images:`` section in node.yaml answers ``POST /v1/images/generations`` (OpenAI-compatible) on its
own port. The first request stops the active profile's engine, starts stable-diffusion.cpp's ``sd-server`` with the
image model, and forwards the request; later requests reuse it. After ``idle_seconds`` with no request the image server
stops and the watchdog loads the active profile again. One GPU holds one model: a P40 cannot keep Gemma 26B (20 GB)
and FLUX.2 Klein (12 GB) at once, and running both got the language model OOM-killed (2026-11-28).

    images:
      server_bin: /home/gaurav/flux/sd.cpp/build/bin/sd-server
      diffusion_model: /home/gaurav/flux/models/flux-2-klein-4b-Q4_0.gguf
      llm: /home/gaurav/flux/models/Qwen3-4B-Q4_K_M.gguf
      vae: /home/gaurav/flux/models/flux2-vae.safetensors
      port: 1238               # sd-server listens on 127.0.0.1 only; the node forwards to it
      steps: 4                 # FLUX.2 Klein is distilled: 4 steps, guidance 1
      cfg_scale: 1.0
      idle_seconds: 180
      memory_max: 9G
      args: [--offload-to-cpu]

On a media-only node (node.yaml ``media_only: true``) no language model shares the card, so the image model can stay:
``idle_seconds: 0`` starts it with the node, keeps it up, and starts it again if it dies (at most every
``retry_seconds``, 600 by default). The whole card is then the image model's: ``args: []`` drops --offload-to-cpu and
keeps the box's memory for the video renders.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

UNIT = "homellm-image"


class ImageError(RuntimeError):
    pass


class ImageServer:
    def __init__(self, cfg: dict[str, Any], release_gpu: Callable[[], None], restore_gpu: Callable[[], None],
                 event: Callable[[str, str], None]):
        self.cfg = cfg
        self.release_gpu = release_gpu   # stops the language model's engine; the watchdog leaves it stopped
        self.restore_gpu = restore_gpu   # hands the GPU back to the watchdog
        self.event = event
        self.lock = threading.Lock()     # one picture at a time: the GPU draws one
        self.active = False
        self.last_used = 0.0
        self.idle = int(cfg.get("idle_seconds", 180))
        self.resident = self.idle <= 0   # 0: the image model stays up (a media-only node)
        self.retry = int(cfg.get("retry_seconds", 600))
        self.last_try = 0.0
        threading.Thread(target=self._idle_loop, daemon=True, name="image-idle").start()

    # ---- configuration ----------------------------------------------------------------------------------------
    def port(self) -> int:
        return int(self.cfg.get("port", 1238))

    def missing(self) -> list[str]:
        out = [k for k in ("server_bin", "diffusion_model", "llm", "vae") if not self.cfg.get(k)]
        out += [str(self.cfg[k]) for k in ("server_bin", "diffusion_model", "llm", "vae")
                if self.cfg.get(k) and not Path(self.cfg[k]).exists()]
        if not shutil.which("systemd-run"):
            out.append("systemd-run")
        return out

    def command(self) -> list[str]:
        c = self.cfg
        cmd = [os.path.realpath(c["server_bin"]), "--diffusion-model", c["diffusion_model"], "--llm", c["llm"],
               "--vae", c["vae"], "--listen-ip", "127.0.0.1", "--listen-port", str(self.port()),
               "--steps", str(c.get("steps", 4)), "--cfg-scale", str(c.get("cfg_scale", 1.0))]
        return cmd + [str(a) for a in c.get("args", ["--offload-to-cpu"])]

    # ---- the image server ---------------------------------------------------------------------------------------
    def _unit_active(self) -> bool:
        r = subprocess.run(["systemctl", "--user", "is-active", UNIT], capture_output=True, text=True)
        return r.stdout.strip() in ("active", "activating")

    def _ready(self) -> bool:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port()}/v1/models", timeout=3) as r:  # noqa: S310
                return r.status == 200
        except (urllib.error.URLError, OSError, TimeoutError):
            return False

    def _start(self) -> None:
        if self._unit_active() and self._ready():
            return
        lacking = self.missing()
        if lacking:
            raise ImageError(f"image mode is not set up: {', '.join(lacking)}")
        self.event("info", "image mode: freeing the GPU for the image model")
        self.release_gpu()
        subprocess.run(["systemctl", "--user", "stop", UNIT], capture_output=True, timeout=60)
        subprocess.run(["systemctl", "--user", "reset-failed", UNIT], capture_output=True, timeout=10)
        run = ["systemd-run", "--user", f"--unit={UNIT}", "--collect", "--quiet", "-p", "Restart=no"]
        if self.cfg.get("memory_max"):
            run += ["-p", f"MemoryMax={self.cfg['memory_max']}"]
        r = subprocess.run(run + self.command(), capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            raise ImageError(f"systemd-run failed: {r.stderr[-400:]}")
        deadline = time.time() + 300
        while time.time() < deadline:
            if self._ready():
                self.active = True
                self.event("info", "image mode: the image model is up")
                return
            if not self._unit_active():
                break
            time.sleep(2)
        self.stop()
        raise ImageError("the image server did not come up")

    def stop(self) -> None:
        subprocess.run(["systemctl", "--user", "stop", UNIT], capture_output=True, timeout=60)
        subprocess.run(["systemctl", "--user", "reset-failed", UNIT], capture_output=True, timeout=10)
        if self.active:
            self.active = False
            self.event("info", "image mode: done, the GPU goes back to the language model")
        self.restore_gpu()

    def generate(self, body: dict[str, Any]) -> dict[str, Any]:
        if not str(body.get("prompt") or "").strip():
            raise ImageError("prompt is empty")
        with self.lock:
            self.last_used = time.time()
            self._start()
            req = urllib.request.Request(f"http://127.0.0.1:{self.port()}/v1/images/generations",
                                         data=json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=900) as r:  # noqa: S310 - the local sd-server
                    out = json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                said = e.read().decode("utf-8", "replace")[:300]
                raise ImageError(f"the image server answered HTTP {e.code}: {said}") from e
            except (urllib.error.URLError, OSError, TimeoutError) as e:
                raise ImageError(f"the image server failed: {e}") from e
            finally:
                self.last_used = time.time()
            return out

    def keep_up(self) -> None:
        """A resident image model is up, or started now; a start that failed waits ``retry`` seconds."""
        if not self.resident or self.lock.locked() or time.time() - self.last_try < self.retry:
            return
        with self.lock:
            if self._unit_active() and self._ready():
                self.active = True
                return
            self.last_try = time.time()
            try:
                self._start()
            except ImageError as e:
                self.event("alert", f"image mode: the resident image model is down: {e}")

    def _idle_loop(self) -> None:
        if self.resident:
            time.sleep(5)    # let the node finish starting
        while True:
            if self.resident:
                self.keep_up()
                time.sleep(60)
                continue
            time.sleep(15)
            if self.active and not self.lock.locked() and time.time() - self.last_used > self.idle:
                with self.lock:
                    if self.active and time.time() - self.last_used > self.idle:
                        self.stop()
