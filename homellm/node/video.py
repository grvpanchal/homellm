"""Video mode: HyperFrames projects rendered to video on this node, one at a time.

A node with a ``video:`` section in node.yaml answers, on its own port:

    POST   /v1/video/renders              the project as a .tar.gz body (index.html at its root, or in its one
                                          top folder);
                                          query: quality, fps, format, resolution, gpu; 202 {"id", "state": "queued"}
    GET    /v1/video/renders              the renders this node knows, newest first
    GET    /v1/video/renders/{id}         {"id", "state": queued | rendering | done | failed, "error", "seconds",
                                          "bytes"}
    GET    /v1/video/renders/{id}/file    the rendered file
    DELETE /v1/video/renders/{id}         a queued render is dropped, a running one stopped

HyperFrames (heygen-com/hyperframes, Apache-2.0) renders HTML by seeking a paused timeline frame by frame in headless
Chrome and encodes the frames with FFmpeg, on the node's GPU (NVENC) when ``gpu`` is on. A render runs in a transient
user unit with a memory cap and a time limit, with HyperFrames' telemetry off (HYPERFRAMES_NO_TELEMETRY, DO_NOT_TRACK),
and with every file outside the project refused (--refuse-outside-files): a project arrives from the LAN, so it reads
nothing of the node's but its own folder. Renders wait in line: two at once starve each other of the CPU.

    video:
      hyperframes: /home/gaurav/.local/opt/hyperframes/bin/hyperframes
      path: [/home/gaurav/.local/opt/node22/bin, /home/gaurav/.local/opt/ffmpeg/bin]   # Node 22.19+, FFmpeg
      work_dir: /home/gaurav/video/renders
      workers: 2               # Chrome processes per render, ~256 MB each
      gpu: true                # NVENC for MP4 unless a request says gpu=false
      memory_max: 6G
      timeout_s: 3600
      max_upload_mb: 500
      keep: 20                 # finished renders kept on disk, the oldest dropped first
"""

from __future__ import annotations

import io
import json
import queue
import re
import shutil
import subprocess
import tarfile
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

UNIT = "homellm-video"
QUALITIES = ("draft", "looks", "delivery", "standard", "high")
FORMATS = ("mp4", "webm", "mov", "gif")
JOB_ID = re.compile(r"^[0-9a-f]{12}$")
FPS = re.compile(r"^(?:[1-9][0-9]{0,2}|[1-9][0-9]{0,5}/[1-9][0-9]{0,5})$")
RESOLUTION = re.compile(r"^[a-z0-9-]{1,24}$")
FINISHED = ("done", "failed")


class VideoError(RuntimeError):
    def __init__(self, msg: str, status: int = 503):
        super().__init__(msg)
        self.status = status


def unpack(data: bytes, dest: Path, limit: int) -> Path:
    """Extract a project archive into ``dest`` and return the folder holding its index.html. Only regular files and
    folders, nothing outside ``dest``, at most ``limit`` bytes in all: an archive from the LAN is read as data."""
    try:
        tar = tarfile.open(fileobj=io.BytesIO(data), mode="r:*")
    except (tarfile.TarError, OSError) as e:
        raise VideoError(f"the body is not a tar archive: {e}", 400) from e
    with tar:
        total = 0
        members = tar.getmembers()
        for m in members:
            parts = PurePosixPath(m.name).parts
            if m.name.startswith("/") or ".." in parts:
                raise VideoError(f"the archive names a path outside the project: {m.name}", 400)
            if not (m.isfile() or m.isdir()):
                raise VideoError(f"the archive holds a link or device, not a file: {m.name}", 400)
            total += m.size
            if total > limit:
                raise VideoError(f"the project unpacks to more than {limit // 1048576} MB", 413)
        if hasattr(tarfile, "data_filter"):
            tar.extractall(dest, members=members, filter="data")
        else:  # Python before 3.10.12: the checks above are the filter
            tar.extractall(dest, members=members)  # noqa: S202
    if (dest / "index.html").is_file():
        return dest
    tops = [p for p in dest.iterdir() if not p.name.startswith(".")]
    if len(tops) == 1 and (tops[0] / "index.html").is_file():
        return tops[0]
    raise VideoError("no index.html at the project's root: send the HyperFrames project folder", 400)


class VideoRenderer:
    def __init__(self, cfg: dict[str, Any], event: Callable[[str, str], None]):
        self.cfg = cfg
        self.event = event
        self.root = Path(str(cfg.get("work_dir") or "~/video/renders")).expanduser()
        self.lock = threading.Lock()
        self.jobs: dict[str, dict[str, Any]] = {}
        self.line: queue.Queue[str] = queue.Queue()
        self.running: str | None = None
        self._load()
        threading.Thread(target=self._worker, daemon=True, name="video-render").start()

    # ---- configuration ----------------------------------------------------------------------------------------
    def missing(self) -> list[str]:
        hf = self.cfg.get("hyperframes")
        out = ["hyperframes"] if not hf else ([] if Path(hf).exists() else [str(hf)])
        out += [str(p) for p in self.cfg.get("path") or [] if not Path(p).is_dir()]
        if not shutil.which("systemd-run"):
            out.append("systemd-run")
        return out

    def options(self, q: dict[str, Any]) -> dict[str, Any]:
        """The render's options from the request's query, checked: a value the CLI would refuse is refused here."""
        quality = str(q.get("quality") or self.cfg.get("quality") or "looks")
        fmt = str(q.get("format") or "mp4")
        if quality not in QUALITIES:
            raise VideoError(f"quality must be one of {', '.join(QUALITIES)}", 400)
        if fmt not in FORMATS:
            raise VideoError(f"format must be one of {', '.join(FORMATS)}", 400)
        out: dict[str, Any] = {"quality": quality, "format": fmt}
        if q.get("fps"):
            if not FPS.match(str(q["fps"])):
                raise VideoError("fps must be a whole number (30) or a ratio (30000/1001)", 400)
            out["fps"] = str(q["fps"])
        if q.get("resolution"):
            if not RESOLUTION.match(str(q["resolution"])):
                raise VideoError("resolution must be a preset name such as landscape or portrait", 400)
            out["resolution"] = str(q["resolution"])
        gpu = q.get("gpu")
        gpu = bool(self.cfg.get("gpu", True)) if gpu in (None, "") else str(gpu).lower() in ("1", "true", "yes", "on")
        out["gpu"] = gpu and fmt == "mp4"   # NVENC encodes H.264/HEVC; WebM, MOV and GIF stay on the CPU
        return out

    def command(self, job: dict[str, Any]) -> list[str]:
        d, o = self.root / job["id"], job["options"]
        cmd = [str(self.cfg["hyperframes"]), "render", str(d / job["project"]), "--output", str(d / job["output"]),
               "--quality", o["quality"], "--format", o["format"], "--workers", str(self.cfg.get("workers", 2)),
               "--refuse-outside-files", "--no-wait", "--json"]
        if o.get("fps"):
            cmd += ["--fps", o["fps"]]
        if o.get("resolution"):
            cmd += ["--resolution", o["resolution"]]
        if o.get("gpu"):
            cmd.append("--gpu")
        return cmd

    def unit_command(self, job: dict[str, Any]) -> list[str]:
        d = self.root / job["id"]
        path = ":".join([str(p) for p in self.cfg.get("path") or []] + ["/usr/local/bin", "/usr/bin", "/bin"])
        run = ["systemd-run", "--user", f"--unit={UNIT}-{job['id']}", "--collect", "--quiet", "--wait",
               "-p", f"WorkingDirectory={d}", "-p", f"StandardOutput=append:{d / 'render.log'}",
               "-p", f"StandardError=append:{d / 'render.log'}",
               "-p", f"RuntimeMaxSec={int(self.cfg.get('timeout_s', 3600))}",
               f"--setenv=PATH={path}", "--setenv=HYPERFRAMES_NO_TELEMETRY=1", "--setenv=DO_NOT_TRACK=1"]
        if self.cfg.get("memory_max"):
            run += ["-p", f"MemoryMax={self.cfg['memory_max']}"]
        return run + self.command(job)

    # ---- the renders ------------------------------------------------------------------------------------------
    def submit(self, data: bytes, query: dict[str, Any]) -> dict[str, Any]:
        lacking = self.missing()
        if lacking:
            raise VideoError(f"video mode is not set up: {', '.join(lacking)}")
        limit = int(self.cfg.get("max_upload_mb", 500)) * 1048576
        if not data:
            raise VideoError("the body is empty: send the project folder as a .tar.gz", 400)
        if len(data) > limit:
            raise VideoError(f"the project is larger than {limit // 1048576} MB", 413)
        opts = self.options(query)
        job_id = uuid.uuid4().hex[:12]
        d = self.root / job_id
        (d / "in").mkdir(parents=True)
        try:
            project = unpack(data, d / "in", 4 * limit)
        except Exception:
            shutil.rmtree(d, ignore_errors=True)
            raise
        job = {"id": job_id, "state": "queued", "options": opts, "created": time.time(),
               "project": project.relative_to(d).as_posix(), "output": f"out.{opts['format']}"}
        with self.lock:
            self.jobs[job_id] = job
            self._save(job)
        self.line.put(job_id)
        self.event("info", f"video: render {job_id} queued ({opts['quality']}, {opts['format']})")
        return self.public(job)

    def get(self, job_id: str) -> dict[str, Any]:
        job = self.jobs.get(job_id) if JOB_ID.match(job_id or "") else None
        if job is None:
            raise VideoError(f"no render {job_id}", 404)
        return job

    def file(self, job_id: str) -> Path:
        job = self.get(job_id)
        if job["state"] != "done":
            raise VideoError(f"render {job_id} is {job['state']}", 409)
        return self.root / job_id / job["output"]

    def cancel(self, job_id: str) -> dict[str, Any]:
        job = self.get(job_id)
        with self.lock:
            if job["state"] == "queued":
                self._finish(job, "failed", error="cancelled")
            elif job["state"] == "rendering":
                job["cancel"] = True
                subprocess.run(["systemctl", "--user", "stop", f"{UNIT}-{job_id}"], capture_output=True, timeout=60)
        return self.public(job)

    def listing(self) -> list[dict[str, Any]]:
        return [self.public(j) for j in sorted(self.jobs.values(), key=lambda j: j["created"], reverse=True)]

    def status(self) -> dict[str, Any]:
        return {"queued": sum(j["state"] == "queued" for j in self.jobs.values()), "rendering": self.running,
                "missing": self.missing()}

    @staticmethod
    def public(job: dict[str, Any]) -> dict[str, Any]:
        return {k: job[k] for k in ("id", "state", "options", "created", "started", "seconds", "bytes", "error")
                if k in job}

    def _worker(self) -> None:
        while True:
            job_id = self.line.get()
            job = self.jobs.get(job_id)
            if job is None or job["state"] != "queued":
                continue
            try:
                self._render(job)
            except Exception as e:  # noqa: BLE001 - the worker must outlive any one render
                with self.lock:
                    self._finish(job, "failed", error=f"{type(e).__name__}: {e}")
            finally:
                self.running = None
                self._prune()

    def _render(self, job: dict[str, Any]) -> None:
        d = self.root / job["id"]
        with self.lock:
            job["state"], job["started"] = "rendering", time.time()
            self.running = job["id"]
            self._save(job)
        self.event("info", f"video: rendering {job['id']}")
        timeout = int(self.cfg.get("timeout_s", 3600)) + 120
        r = subprocess.run(self.unit_command(job), capture_output=True, text=True, timeout=timeout)
        out = d / job["output"]
        with self.lock:
            if r.returncode == 0 and out.is_file() and out.stat().st_size > 0:
                self._finish(job, "done", bytes=out.stat().st_size)
                self.event("info", f"video: {job['id']} done in {job['seconds']} s, {job['bytes'] // 1024} KB")
            else:
                why = "cancelled" if job.get("cancel") else self._why(d, r)
                self._finish(job, "failed", error=why)
                self.event("alert", f"video: {job['id']} failed: {why[:200]}")
        shutil.rmtree(d / "in", ignore_errors=True)   # the project is the caller's; the node keeps the video

    @staticmethod
    def _why(d: Path, r: subprocess.CompletedProcess) -> str:
        """The CLI's own error (its --json envelope), else the log's last lines, else systemd-run's."""
        log = (d / "render.log").read_text(errors="replace") if (d / "render.log").is_file() else ""
        for line in reversed(log.splitlines()):
            try:
                env = json.loads(line)
            except ValueError:
                continue
            if isinstance(env, dict) and (env.get("error") or env.get("message")):
                err = env.get("error")
                return str(err.get("message") if isinstance(err, dict) else err or env.get("message"))[:600]
        tail = "\n".join(log.strip().splitlines()[-6:]) or (r.stderr or "").strip()[-600:]
        return tail[-600:] or f"the render exited {r.returncode}"

    def _finish(self, job: dict[str, Any], state: str, **extra: Any) -> None:
        job.update(extra, state=state)
        if job.get("started"):
            job["seconds"] = round(time.time() - job["started"], 1)
        job.pop("cancel", None)
        self._save(job)

    def _save(self, job: dict[str, Any]) -> None:
        d = self.root / job["id"]
        if d.is_dir():
            (d / "job.json").write_text(json.dumps(job))

    def _load(self) -> None:
        """The renders on disk: finished ones are listed again, one cut short by a restart is failed, not re-run."""
        if not self.root.is_dir():
            self.root.mkdir(parents=True, exist_ok=True)
            return
        for f in self.root.glob("*/job.json"):
            try:
                job = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if not JOB_ID.match(str(job.get("id"))):
                continue
            if job.get("state") not in FINISHED:
                self._finish(job, "failed", error="the node restarted before the render finished")
                shutil.rmtree(f.parent / "in", ignore_errors=True)
            self.jobs[job["id"]] = job

    def _prune(self) -> None:
        keep = int(self.cfg.get("keep", 20))
        with self.lock:
            done = sorted((j for j in self.jobs.values() if j["state"] in FINISHED), key=lambda j: j["created"])
            for job in done[:max(0, len(done) - keep)]:
                shutil.rmtree(self.root / job["id"], ignore_errors=True)
                self.jobs.pop(job["id"], None)
