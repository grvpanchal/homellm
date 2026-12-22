"""Voice mode (homellm/node/voice.py): a cloned voice on demand, beside the language model."""
import importlib
import io
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HOMELLM_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("HOMELLM_STATE_DIR", str(tmp_path / "state"))
    import homellm.common
    import homellm.node.agent
    importlib.reload(homellm.common)
    mod = importlib.reload(homellm.node.agent)
    homellm.common.save_yaml(mod.CONFIG_PATH, {"config_version": 2, "name": "test", "backends": {}, "profiles": {}})
    return mod


def test_voice_routes_are_off_without_config(agent):
    from fastapi.testclient import TestClient
    c = TestClient(agent.create_app("secret"))
    assert c.post("/v1/audio/speech", json={"input": "hi", "voice": "ceo"}).status_code == 404
    assert c.get("/v1/audio/voices").status_code == 404


def test_voice_server_command_voices_and_missing_files(tmp_path):
    from homellm.node.voice import SERVER, VoiceServer
    voices = tmp_path / "voices"
    voices.mkdir()
    (voices / "ceo.wav").write_bytes(b"RIFF one")
    (voices / "Not A Name.wav").write_bytes(b"RIFF two")
    srv = VoiceServer.__new__(VoiceServer)
    srv.cfg, srv._hashes = {"python": str(tmp_path / "python"), "voices_dir": str(voices), "device": "cpu"}, {}
    cmd = srv.command()
    assert cmd[1] == str(SERVER) and SERVER.is_file()
    assert cmd[cmd.index("--device") + 1] == "cpu" and cmd[cmd.index("--port") + 1] == "1239"
    assert str(tmp_path / "python") in srv.missing()
    listed = srv.voices()
    assert [v["name"] for v in listed] == ["ceo"] and len(listed[0]["sha256"]) == 16   # a name, a hash, never the audio
    (voices / "ceo.wav").write_bytes(b"RIFF another recording")
    import os
    os.utime(voices / "ceo.wav", ns=(1, 1))
    assert srv.voices()[0]["sha256"] != listed[0]["sha256"]                          # a new recording, a new hash


def test_an_unknown_voice_is_refused_before_the_model_loads(tmp_path):
    from homellm.node.voice import VoiceError, VoiceServer
    srv = VoiceServer.__new__(VoiceServer)
    srv.cfg, srv._hashes = {"python": "p", "voices_dir": str(tmp_path)}, {}
    srv._start = lambda: pytest.fail("the model must not load for an unknown voice")
    with pytest.raises(VoiceError) as e:
        srv.speak({"input": "Hello.", "voice": "someone-else"})
    assert e.value.status == 404
    with pytest.raises(VoiceError) as e:
        srv.speak({"input": " ", "voice": "ceo"})
    assert e.value.status == 400


def test_the_voice_server_speaks_with_the_recording_read_once(tmp_path):
    pytest.importorskip("soundfile")
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")   # in the voice environment only: the node's own has no torch
    from homellm.node import voice_server

    class Model:
        sr = 24000
        prepared = []

        def prepare_conditionals(self, path):
            self.prepared.append(path)

        def generate(self, text):
            import torch
            return torch.zeros(1, 2400)

    (tmp_path / "ceo.wav").write_bytes(b"RIFF")
    model = Model()
    speaker = voice_server.Speaker(model, tmp_path)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), voice_server.handler(speaker, {"device": "cpu"}))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        for _ in range(2):
            req = urllib.request.Request(f"{url}/speak", data=json.dumps({"text": "Hello.", "voice": "ceo"}).encode(),
                                         method="POST")
            with urllib.request.urlopen(req) as r:
                import soundfile as sf
                data, rate = sf.read(io.BytesIO(r.read()))
            assert rate == 24000 and len(data) == 2400
        assert len(model.prepared) == 1
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(urllib.request.Request(f"{url}/speak", method="POST",
                                                          data=json.dumps({"text": "Hi", "voice": "../x"}).encode()))
        assert e.value.code == 404
        assert np is not None
    finally:
        httpd.shutdown()
