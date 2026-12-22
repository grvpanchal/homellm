import io
import json
import subprocess
import tarfile
import time

import pytest

from homellm.node import video as vid


def tgz(files: dict[str, bytes], links: dict[str, str] | None = None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for name, target in (links or {}).items():
            info = tarfile.TarInfo(name)
            info.type, info.linkname = tarfile.SYMTYPE, target
            tar.addfile(info)
    return buf.getvalue()


@pytest.fixture
def renderer(tmp_path, monkeypatch):
    hf = tmp_path / "bin" / "hyperframes"
    hf.parent.mkdir()
    hf.write_text("#!/bin/sh\n")
    monkeypatch.setattr(vid.shutil, "which", lambda name: f"/usr/bin/{name}")
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if cmd[0] == "systemd-run":
            unit = next(a for a in cmd if a.startswith("--unit="))
            job_dir = tmp_path / "renders" / unit.removeprefix("--unit=homellm-video-")
            out = cmd[cmd.index("--output") + 1]
            if "fail" in (job_dir / "in" / "index.html").read_text():
                (job_dir / "render.log").write_text('{"ok": false, "error": {"message": "no timeline registered"}}\n')
                return subprocess.CompletedProcess(cmd, 1, "", "")
            with open(out, "wb") as f:
                f.write(b"\0\0\0\x18ftypmp42")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(vid.subprocess, "run", fake_run)
    events = []
    cfg = {"hyperframes": str(hf), "path": [str(tmp_path / "bin")], "work_dir": str(tmp_path / "renders"), "keep": 2}
    r = vid.VideoRenderer(cfg, lambda level, msg: events.append((level, msg)))
    r.calls, r.events = calls, events
    return r


def wait(r, job_id, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        job = r.get(job_id)
        if job["state"] in vid.FINISHED:
            return job
        time.sleep(0.02)
    raise AssertionError(f"render {job_id} still {r.get(job_id)['state']}")


def test_a_project_unpacks_at_its_root_or_in_its_one_top_folder(tmp_path):
    a = tmp_path / "a"
    a.mkdir()
    assert vid.unpack(tgz({"index.html": b"<html>", "assets/logo.svg": b"<svg/>"}), a, 1 << 20) == a
    b = tmp_path / "b"
    b.mkdir()
    assert vid.unpack(tgz({"film/index.html": b"<html>"}), b, 1 << 20) == b / "film"
    c = tmp_path / "c"
    c.mkdir()
    with pytest.raises(vid.VideoError) as e:
        vid.unpack(tgz({"notes.txt": b"hi"}), c, 1 << 20)
    assert e.value.status == 400 and "index.html" in str(e.value)


@pytest.mark.parametrize("files, links, words", [
    ({"../escape.html": b"x"}, None, "outside the project"),
    ({"/etc/cron.d/x": b"x"}, None, "outside the project"),
    ({"index.html": b"x"}, {"assets/key": "/home/gaurav/.ssh/id_ed25519"}, "link or device"),
])
def test_an_archive_from_the_lan_is_read_as_data(tmp_path, files, links, words):
    with pytest.raises(vid.VideoError) as e:
        vid.unpack(tgz(files, links), tmp_path, 1 << 20)
    assert e.value.status == 400 and words in str(e.value)
    assert not (tmp_path.parent / "escape.html").exists()


def test_a_project_larger_than_the_limit_is_refused(tmp_path):
    with pytest.raises(vid.VideoError) as e:
        vid.unpack(tgz({"index.html": b"x" * 2048}), tmp_path, 1024)
    assert e.value.status == 413


def test_options_are_checked_and_nvenc_is_only_for_mp4(renderer):
    assert renderer.options({}) == {"quality": "looks", "format": "mp4", "gpu": True}
    assert renderer.options({"format": "webm"})["gpu"] is False
    assert renderer.options({"gpu": "false"})["gpu"] is False
    assert renderer.options({"fps": "30000/1001"})["fps"] == "30000/1001"
    for bad in ({"quality": "ultra"}, {"format": "avi"}, {"fps": "30; rm -rf /"}, {"resolution": "1920x1080 --debug"}):
        with pytest.raises(vid.VideoError) as e:
            renderer.options(bad)
        assert e.value.status == 400


def test_a_render_runs_in_a_capped_unit_with_telemetry_off_and_outside_files_refused(renderer):
    job = renderer.submit(tgz({"index.html": b"<html>"}), {"quality": "draft", "fps": "30"})
    done = wait(renderer, job["id"])
    assert done["state"] == "done" and done["bytes"] > 0
    run = next(c for c in renderer.calls if c[0] == "systemd-run")
    assert "--setenv=HYPERFRAMES_NO_TELEMETRY=1" in run and "--setenv=DO_NOT_TRACK=1" in run
    assert any(a.startswith("--setenv=PATH=" + renderer.cfg["path"][0]) for a in run)
    assert "--wait" in run and any(a.startswith("RuntimeMaxSec=") for a in run)
    cli = run[run.index(renderer.cfg["hyperframes"]):]
    assert cli[1] == "render" and "--refuse-outside-files" in cli and "--no-wait" in cli and "--gpu" in cli
    assert cli[cli.index("--quality") + 1] == "draft" and cli[cli.index("--fps") + 1] == "30"
    assert renderer.file(job["id"]).read_bytes().startswith(b"\0\0\0\x18ftyp")
    assert not (renderer.root / job["id"] / "in").exists()     # the project is the caller's; the video stays


def test_a_failed_render_says_why_in_the_clis_own_words(renderer):
    job = renderer.submit(tgz({"index.html": b"fail"}), {})
    done = wait(renderer, job["id"])
    assert done["state"] == "failed" and done["error"] == "no timeline registered"
    with pytest.raises(vid.VideoError) as e:
        renderer.file(job["id"])
    assert e.value.status == 409
    assert any(level == "alert" for level, _ in renderer.events)


def test_unknown_ids_and_bodies_are_refused(renderer):
    for bad in ("nope", "../../etc", "0123456789ab"):
        with pytest.raises(vid.VideoError) as e:
            renderer.get(bad)
        assert e.value.status == 404
    with pytest.raises(vid.VideoError) as e:
        renderer.submit(b"", {})
    assert e.value.status == 400
    with pytest.raises(vid.VideoError) as e:
        renderer.submit(b"not a tar", {})
    assert e.value.status == 400 and not any(renderer.root.iterdir())


def test_a_restart_fails_the_render_it_cut_short_and_old_renders_are_dropped(renderer, tmp_path):
    ids = [renderer.submit(tgz({"index.html": b"<html>"}), {})["id"] for _ in range(3)]
    for job_id in ids:
        wait(renderer, job_id)
    time.sleep(0.1)
    assert len(renderer.jobs) == 2 and ids[0] not in renderer.jobs    # keep: 2
    cut = renderer.root / "0123456789ab"
    cut.mkdir()
    (cut / "job.json").write_text(json.dumps({"id": "0123456789ab", "state": "rendering", "created": time.time(),
                                              "started": time.time(), "options": {}, "output": "out.mp4"}))
    again = vid.VideoRenderer(renderer.cfg, lambda *a: None)
    assert again.get("0123456789ab")["state"] == "failed" and "restarted" in again.get("0123456789ab")["error"]
    assert again.get(ids[2])["state"] == "done"


def test_a_queued_render_can_be_dropped(renderer, monkeypatch):
    renderer.running = "busy"
    monkeypatch.setattr(renderer.line, "put", lambda job_id: None)   # it stays in line
    job = renderer.submit(tgz({"index.html": b"<html>"}), {})
    assert renderer.cancel(job["id"])["state"] == "failed" and renderer.get(job["id"])["error"] == "cancelled"


def test_missing_tools_are_named(tmp_path, monkeypatch):
    monkeypatch.setattr(vid.shutil, "which", lambda name: None)
    r = vid.VideoRenderer({"hyperframes": str(tmp_path / "nope"), "path": [str(tmp_path / "node22")],
                           "work_dir": str(tmp_path / "r")}, lambda *a: None)
    assert r.missing() == [str(tmp_path / "nope"), str(tmp_path / "node22"), "systemd-run"]
    with pytest.raises(vid.VideoError) as e:
        r.submit(tgz({"index.html": b"x"}), {})
    assert e.value.status == 503 and "not set up" in str(e.value)
