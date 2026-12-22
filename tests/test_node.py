import importlib

import pytest


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HOMELLM_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("HOMELLM_STATE_DIR", str(tmp_path / "state"))
    import homellm.common
    import homellm.node.agent
    importlib.reload(homellm.common)
    mod = importlib.reload(homellm.node.agent)
    homellm.common.save_yaml(mod.CONFIG_PATH, {
        "config_version": 2,
        "name": "test",
        "backends": {},
        "profiles": {"gemma": {"backend": "llamacpp", "model": "gemma.gguf"}},
    })
    return mod


def test_profiles_merge_and_delete(agent):
    node = agent.Node("tok")
    node.save_profile("qwen", {"backend": "llamacpp", "model": "q.gguf"})
    assert set(node.profiles()) == {"gemma", "qwen"}
    node.delete_profile("qwen")
    assert set(node.profiles()) == {"gemma"}
    with pytest.raises(agent.HTTPException):
        node.delete_profile("gemma")  # defined in node.yaml, not deletable from the API


def test_active_profile_persists(agent):
    node = agent.Node("tok")
    node.set_active("gemma")
    assert agent.Node("tok").active == "gemma"
    with pytest.raises(agent.HTTPException):
        node.set_active("nope")


def test_missing_backend_is_an_error_not_a_crash(agent):
    node = agent.Node("tok")
    node.set_active("gemma")
    node.tick()
    assert node.state == "error"
    assert "not enabled" in node.last_error


def test_health_endpoint_needs_no_auth_but_status_does(agent):
    from fastapi.testclient import TestClient
    app = agent.create_app("secret")
    c = TestClient(app)  # not entering the context: skips the watchdog thread and mDNS
    assert c.get("/health").json()["service"] == "homellm-node"
    assert c.get("/status").status_code == 401
    assert c.get("/status", headers={"Authorization": "Bearer wrong"}).status_code == 403
    assert c.get("/status", headers={"Authorization": "Bearer secret"}).json()["name"] == "test"


class FakeBackend:
    name = "llamacpp"

    def __init__(self, loaded=None):
        self.loaded_id = loaded
        self.stopped = False

    def available(self):
        return True

    def is_ready(self, name, profile):
        return name == self.loaded_id

    def loaded(self):
        return [self.loaded_id] if self.loaded_id else []

    def server_pid(self):
        return 4242 if self.loaded_id else None

    def unavailable_reason(self):
        return ""

    def engine_info(self):
        return {"managed": True, "tag": "b1"}

    def stop(self):
        self.stopped = True
        self.loaded_id = None

    def health(self):
        return {"warnings": []}

    def port(self):
        return 1236


def test_fresh_node_adopts_loaded_model_and_never_unloads(agent):
    node = agent.Node("tok")
    fake = FakeBackend(loaded="gemma")
    node.backends = {"llamacpp": fake}
    node.tick()
    assert node.active == "gemma" and node.state == "ready" and not fake.stopped


def test_fresh_node_with_unknown_model_stays_idle(agent):
    node = agent.Node("tok")
    fake = FakeBackend(loaded="something-else")
    node.backends = {"llamacpp": fake}
    node.tick()
    assert node.active is None and node.state == "idle" and not fake.stopped


def test_explicit_stop_unloads(agent):
    node = agent.Node("tok")
    fake = FakeBackend(loaded="gemma")
    node.backends = {"llamacpp": fake}
    node.set_active(None)
    node.tick()
    assert fake.stopped and node.state == "stopped"


def test_controller_keeps_gpu_history_and_skips_display_gpus(tmp_path, monkeypatch):
    from homellm.controller import app as ctl_app
    monkeypatch.setattr(ctl_app, "CONFIG_PATH", tmp_path / "controller.yaml")
    monkeypatch.setattr(ctl_app, "NODES_PATH", tmp_path / "nodes.yaml")
    ctl = ctl_app.Controller("tok", "key")
    st = {"name": "n1", "ip": "10.0.0.5", "active": "m",
          "gpus": [{"index": 0, "name": "P4", "vram_used_mb": 4000, "vram_total_mb": 7680, "util_pct": 40,
                    "temp_c": 61},
                   {"index": 1, "name": "AMD GPU", "vram_used_mb": 200, "vram_total_mb": 512, "util_pct": 0,
                    "temp_c": None},
                   {"index": 2, "vendor": "amd", "name": "AMD GPU", "vram_used_mb": 500, "vram_total_mb": 2048,
                    "util_pct": 5, "temp_c": 38}]}
    ctl.nodes["n1"] = {"id": "n1", "name": "n1", "url": "http://10.0.0.5:8765", "online": True, "status": st}
    ctl.record_gpus("n1", st)
    ctl.record_gpus("n1", {**st, "gpus": [{**st["gpus"][0], "temp_c": 63}]})
    gpus = ctl.gpus()
    assert [g["name"] for g in gpus] == ["P4"]
    assert gpus[0]["ip"] == "10.0.0.5" and gpus[0]["history"]["temp_c"] == [61, 63]


def test_gpu_page_and_api_are_open_but_admin_api_is_not(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from homellm.controller import app as ctl_app
    monkeypatch.setattr(ctl_app, "CONFIG_PATH", tmp_path / "controller.yaml")
    monkeypatch.setattr(ctl_app, "NODES_PATH", tmp_path / "nodes.yaml")
    for k in ("HOMELLM_CLUSTER_TOKEN", "LITELLM_MASTER_KEY", "HOMELLM_ADMIN_TOKEN"):
        monkeypatch.setenv(k, "secret")
    c = TestClient(ctl_app.create_app())  # not entering the context: skips polling and mDNS
    assert c.get("/gpus").status_code == 200
    r = c.get("/api/gpus")
    assert r.status_code == 200 and r.json()["gpus"] == []
    assert c.get("/api/overview").status_code == 401


def test_image_mode_frees_the_gpu_and_gives_it_back(agent):
    node = agent.Node("tok")
    fake = FakeBackend(loaded="gemma")
    node.backends = {"llamacpp": fake}
    node.tick()
    assert node.state == "ready"
    node.release_gpu()
    assert fake.stopped and node.image_mode
    node.tick()                                    # the watchdog leaves the GPU to the image model
    assert node.state == "image" and fake.loaded_id is None
    node.restore_gpu()
    assert not node.image_mode and node.state == "loading"


def test_image_route_is_off_without_config(agent):
    from fastapi.testclient import TestClient
    c = TestClient(agent.create_app("secret"))
    assert c.post("/v1/images/generations", json={"prompt": "a cat"}).status_code == 404


def test_image_server_command_and_missing_files(tmp_path):
    from homellm.node.images import ImageServer
    cfg = {"server_bin": str(tmp_path / "sd-server"), "diffusion_model": "m.gguf", "llm": "l.gguf", "vae": "v.st"}
    srv = ImageServer.__new__(ImageServer)
    srv.cfg = cfg
    cmd = srv.command()
    assert cmd[cmd.index("--steps") + 1] == "4" and cmd[cmd.index("--cfg-scale") + 1] == "1.0"
    assert cmd[cmd.index("--listen-ip") + 1] == "127.0.0.1" and "--offload-to-cpu" in cmd
    assert str(tmp_path / "sd-server") in srv.missing()


def media_node(agent, **extra):
    cfg = agent.load_yaml(agent.CONFIG_PATH)
    agent.save_yaml(agent.CONFIG_PATH, {**cfg, "media_only": True, **extra})
    return agent.Node("tok")


def test_a_media_only_node_loads_no_language_model(agent):
    node = media_node(agent)
    fake = FakeBackend(loaded="gemma")              # left running from before the node became media-only
    node.backends = {"llamacpp": fake}
    node.tick()
    assert fake.stopped and node.state == "media"
    with pytest.raises(agent.HTTPException) as e:
        node.set_active("gemma")
    assert e.value.status_code == 409
    node.set_active(None)                           # stopping is always allowed
    assert node.status()["media_only"] is True


def test_image_mode_on_a_media_only_node_hands_back_to_media(agent):
    node = media_node(agent)
    node.backends = {"llamacpp": FakeBackend()}
    node.release_gpu()
    node.restore_gpu()
    assert node.state == "media"


def test_voice_waits_for_a_media_only_node_unless_the_card_holds_both(agent, tmp_path):
    from fastapi.testclient import TestClient
    voices = tmp_path / "voices"
    voices.mkdir()
    cfg = agent.load_yaml(agent.CONFIG_PATH)
    agent.save_yaml(agent.CONFIG_PATH, {**cfg, "voice": {"python": "/usr/bin/python3", "voices_dir": str(voices)}})
    agent.save_yaml(agent.STATE_PATH, {"active": "gemma", "stopped": False})
    c = TestClient(agent.create_app("secret"))
    assert c.get("/v1/audio/voices").status_code == 409
    agent.save_yaml(agent.CONFIG_PATH, {**cfg, "voice": {"python": "/usr/bin/python3", "voices_dir": str(voices),
                                                          "beside_language_model": True}})
    assert TestClient(agent.create_app("secret")).get("/v1/audio/voices").json() == {"voices": []}
    agent.save_yaml(agent.CONFIG_PATH, {**cfg, "media_only": True,
                                        "voice": {"python": "/usr/bin/python3", "voices_dir": str(voices)}})
    assert TestClient(agent.create_app("secret")).get("/v1/audio/voices").status_code == 200


def test_resident_image_model_stays_up_and_is_tried_again_after_a_pause(tmp_path, monkeypatch):
    from homellm.node import images
    srv = images.ImageServer.__new__(images.ImageServer)
    srv.cfg, srv.event = {"idle_seconds": 0}, lambda *a: None
    srv.lock, srv.active, srv.resident, srv.retry, srv.last_try = images.threading.Lock(), False, True, 600, 0.0
    starts = []
    monkeypatch.setattr(srv, "_unit_active", lambda: False)
    monkeypatch.setattr(srv, "_ready", lambda: False)

    def start():
        starts.append(1)
        raise images.ImageError("sd-server missing")
    monkeypatch.setattr(srv, "_start", start)
    srv.keep_up()
    srv.keep_up()                                   # within retry_seconds: not tried again
    assert len(starts) == 1
    srv.last_try -= 601
    srv.keep_up()
    assert len(starts) == 2


def test_video_routes_are_off_without_config_and_render_with_it(agent, tmp_path, monkeypatch):
    import io
    import tarfile

    from fastapi.testclient import TestClient

    from homellm.node import video
    assert TestClient(agent.create_app("secret")).post("/v1/video/renders", content=b"x").status_code == 404
    hf = tmp_path / "hyperframes"
    hf.write_text("")
    cfg = agent.load_yaml(agent.CONFIG_PATH)
    agent.save_yaml(agent.CONFIG_PATH, {**cfg, "media_only": True,
                                        "video": {"hyperframes": str(hf), "work_dir": str(tmp_path / "r")}})
    monkeypatch.setattr(video.shutil, "which", lambda n: "/usr/bin/" + n)
    monkeypatch.setattr(video.VideoRenderer, "_worker", lambda self: None)    # stays queued
    c = TestClient(agent.create_app("secret"))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo("index.html")
        info.size = 6
        tar.addfile(info, io.BytesIO(b"<html>"))
    r = c.post("/v1/video/renders?quality=draft", content=buf.getvalue(), headers={"Content-Type": "application/gzip"})
    assert r.status_code == 202 and r.json()["state"] == "queued"
    job = r.json()["id"]
    assert c.get(f"/v1/video/renders/{job}").json()["options"]["quality"] == "draft"
    assert c.get(f"/v1/video/renders/{job}/file").status_code == 409
    assert c.get("/v1/video/renders").json()["renders"][0]["id"] == job
    assert c.post("/v1/video/renders?quality=ultra", content=buf.getvalue()).status_code == 400
    assert c.delete(f"/v1/video/renders/{job}").json()["state"] == "failed"
