import json
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from defooocus.engine.comfy.client import ComfyClient, ComfyError
from defooocus.engine.comfy.events import (
    ExecutingEvent,
    PreviewImageEvent,
    ProgressEvent,
    parse_message,
)


class FakeComfyHandler(BaseHTTPRequestHandler):
    received = []

    def log_message(self, format, *args):
        return

    def _send(self, code, payload, content_type="application/json"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/system_stats":
            self._send(200, {"system": {"ram_total": 1}})
        elif self.path == "/models":
            self._send(200, ["checkpoints", "loras"])
        elif self.path == "/models/checkpoints":
            self._send(200, ["model.safetensors"])
        elif self.path == "/queue":
            self._send(200, {"queue_pending": [], "queue_running": []})
        elif self.path == "/history/pid":
            self._send(200, {"pid": {"outputs": {}}})
        elif self.path.startswith("/view?"):
            self._send(200, b"PNGDATA", "image/png")
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        type(self).received.append((self.path, dict(self.headers), raw))
        if self.path == "/prompt":
            payload = json.loads(raw)
            if payload.get("prompt", {}).get("bad"):
                self._send(400, {"error": "bad prompt", "node_errors": {}})
            elif payload.get("prompt", {}).get("nodes_bad"):
                self._send(200, {"prompt_id": "pid", "node_errors": {"1": "oops"}})
            else:
                self._send(200, {"prompt_id": "pid", "number": 1, "node_errors": {}})
        elif self.path in ("/interrupt", "/queue", "/free"):
            self._send(200, {})
        elif self.path in ("/upload/image", "/upload/mask"):
            self._send(200, {"name": "uploaded.png", "subfolder": "", "type": "input"})
        else:
            self._send(404, {"error": "not found"})


@pytest.fixture()
def client():
    FakeComfyHandler.received = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeComfyHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield ComfyClient("127.0.0.1", server.server_port)
    finally:
        server.shutdown()
        server.server_close()


def test_basic_get_requests(client):
    assert client.get_system_stats()["system"]["ram_total"] == 1
    assert client.list_model_folders() == ["checkpoints", "loras"]
    assert client.get_models("checkpoints") == ["model.safetensors"]
    assert client.get_history("pid") == {"pid": {"outputs": {}}}
    assert client.view_image("a.png", "sub", "output") == b"PNGDATA"


def test_post_prompt(client):
    prompt_id = client.post_prompt({"1": {"class_type": "KSampler", "inputs": {}}}, extra_data={"x": 1})
    assert prompt_id == "pid"
    path, headers, raw = FakeComfyHandler.received[-1]
    assert path == "/prompt"
    payload = json.loads(raw)
    assert payload["client_id"] == client.client_id
    assert payload["extra_data"] == {"x": 1}


def test_post_prompt_errors(client):
    with pytest.raises(ComfyError):
        client.post_prompt({"bad": True})
    with pytest.raises(ComfyError, match="node errors"):
        client.post_prompt({"nodes_bad": True})


def test_upload_image_is_multipart(client, tmp_path):
    image = tmp_path / "photo.png"
    image.write_bytes(b"IMAGEDATA")
    result = client.upload_image(image)
    assert result["name"] == "uploaded.png"
    path, headers, raw = FakeComfyHandler.received[-1]
    assert path == "/upload/image"
    assert "multipart/form-data" in headers["Content-Type"]
    assert b'name="image"; filename="photo.png"' in raw
    assert b"IMAGEDATA" in raw
    assert b'name="overwrite"' in raw


def test_queue_helpers(client):
    client.interrupt()
    client.clear_queue()
    client.free()
    paths = [path for path, _, _ in FakeComfyHandler.received]
    assert "/interrupt" in paths
    assert "/free" in paths


def test_parse_text_events():
    assert parse_message(json.dumps({"type": "executing", "data": {"node": "5", "prompt_id": "p"}})) == ExecutingEvent("5", "p")
    progress = parse_message(json.dumps({"type": "progress", "data": {"value": 2, "max": 10, "node": "5", "prompt_id": "p"}}))
    assert progress == ProgressEvent(2, 10, "5", "p")


def test_parse_binary_preview():
    message = struct.pack(">I", 1) + struct.pack(">I", 2) + b"PNGDATA"
    event = parse_message(message)
    assert isinstance(event, PreviewImageEvent)
    assert event.image_bytes == b"PNGDATA"
    assert event.mime == "image/png"


def test_parse_binary_preview_with_metadata():
    metadata = json.dumps({"image_type": "image/jpeg", "prompt_id": "p"}).encode()
    message = (
        struct.pack(">I", 4)
        + struct.pack(">I", len(metadata))
        + metadata
        + b"JPEGDATA"
    )
    event = parse_message(message)
    assert event.image_bytes == b"JPEGDATA"
    assert event.mime == "image/jpeg"
    assert event.metadata["prompt_id"] == "p"
