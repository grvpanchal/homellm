"""The voice model's own server, started by homellm voice mode (voice.py) with the python of the environment
Chatterbox is installed in (its torch is not homellm's), so it imports nothing of homellm. It listens on 127.0.0.1 only; the node
forwards to it.

    python voice_server.py --port 1239 --voices /home/gaurav/voice/voices --device cuda --threads 2

``POST /speak`` {"text": ..., "voice": <name>} answers a WAV of the text spoken in the voice cloned from
``<voices>/<name>.wav``; ``GET /health`` answers {"ok": true, "device": ..., "model": ...}. The model loads once, and a
voice's recording is read again only when another voice is asked for or the file changes.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,40}$")
MAX_CHARS = 1000


class Speaker:
    def __init__(self, model, folder: Path):
        self.model, self.folder = model, folder
        self.lock = threading.Lock()   # one line at a time: the GPU speaks one
        self.current = None            # the voice whose recording the model holds, and its file's mtime

    def speak(self, text: str, name: str) -> bytes:
        import soundfile as sf
        import torch

        path = self.folder / f"{name}.wav"
        if not NAME.match(name) or not path.is_file():
            raise KeyError(name)
        with self.lock:
            stamp = (name, path.stat().st_mtime_ns)
            if self.current != stamp:
                self.model.prepare_conditionals(str(path))
                self.current = stamp
            with torch.inference_mode():
                wav = self.model.generate(text)
        buf = io.BytesIO()
        sf.write(buf, wav.detach().cpu().numpy().reshape(-1), self.model.sr, format="WAV")
        return buf.getvalue()


def handler(speaker: Speaker, about: dict):
    class Handler(BaseHTTPRequestHandler):
        def _json(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                self._json(200, {"ok": True, **about})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if self.path != "/speak":
                return self._json(404, {"error": "not found"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except ValueError:
                return self._json(400, {"error": "the body is not JSON"})
            text, name = str(body.get("text") or "").strip(), str(body.get("voice") or "")
            if not text or len(text) > MAX_CHARS:
                return self._json(400, {"error": f"text must be 1 to {MAX_CHARS} characters"})
            try:
                wav = speaker.speak(text, name)
            except KeyError:
                return self._json(404, {"error": f"no voice named {name!r}"})
            except Exception as e:  # noqa: BLE001 - the model's own failure, told to the node
                return self._json(500, {"error": f"{type(e).__name__}: {e}"[:400]})
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav)))
            self.end_headers()
            self.wfile.write(wav)

        def log_message(self, fmt, *args):  # the node logs what matters
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=1239)
    ap.add_argument("--voices", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    import torch

    torch.set_num_threads(max(1, a.threads))
    device = a.device if a.device == "cpu" or torch.cuda.is_available() else "cpu"
    try:
        from chatterbox.tts_turbo import ChatterboxTurboTTS as Model
    except ImportError:
        from chatterbox.tts import ChatterboxTTS as Model
    model = Model.from_pretrained(device=device)
    about = {"device": device, "model": Model.__name__}
    print(f"voice server: {Model.__name__} on {device}, 127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), handler(Speaker(model, Path(a.voices)), about)).serve_forever()


if __name__ == "__main__":
    main()
