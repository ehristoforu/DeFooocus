from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from urllib import error, parse, request
import uuid

from .events import EngineEvent, parse_message


class EngineError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, body: str = ""):
        super().__init__(message)
        self.status = status
        self.body = body


class EngineClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 8188, timeout: float = 30.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.client_id = uuid.uuid4().hex

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def ws_url(self) -> str:
        return f"ws://{self.host}:{self.port}/ws?clientId={self.client_id}"

    def _request(
        self,
        method: str,
        path: str,
        *,
        payload: Any = None,
        raw_body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> bytes:
        url = f"{self.base_url}{path}"
        body = raw_body
        request_headers = dict(headers or {})
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            request_headers.setdefault("Content-Type", "application/json")
        req = request.Request(url, data=body, headers=request_headers, method=method.upper())
        try:
            with request.urlopen(req, timeout=timeout or self.timeout) as response:
                return response.read()
        except error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise EngineError(
                f"engine {method.upper()} {path} failed: {exc.code} {error_body}",
                status=exc.code,
                body=error_body,
            ) from exc
        except error.URLError as exc:
            raise EngineError(f"engine request failed: {exc.reason}") from exc

    def _json(self, method: str, path: str, **kwargs) -> Any:
        raw = self._request(method, path, **kwargs)
        if not raw:
            return None
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EngineError(f"engine returned invalid JSON for {path}") from exc

    def get_system_stats(self) -> dict:
        return self._json("GET", "/system_stats")

    def get_object_info(self, node_class: str | None = None) -> dict:
        path = "/object_info" if node_class is None else f"/object_info/{parse.quote(node_class)}"
        return self._json("GET", path)

    def list_model_folders(self) -> list[str]:
        return self._json("GET", "/models")

    def get_models(self, folder: str) -> list[str]:
        return self._json("GET", f"/models/{parse.quote(folder)}")

    def get_queue(self) -> dict:
        return self._json("GET", "/queue")

    def get_history(self, prompt_id: str | None = None) -> dict:
        path = "/history" if prompt_id is None else f"/history/{parse.quote(prompt_id)}"
        return self._json("GET", path)

    def post_prompt(
        self,
        prompt: dict,
        *,
        client_id: str | None = None,
        extra_data: dict | None = None,
        front: bool = False,
    ) -> str:
        payload = {
            "prompt": prompt,
            "client_id": client_id or self.client_id,
            "extra_data": extra_data or {},
        }
        if front:
            payload["front"] = True
        response = self._json("POST", "/prompt", payload=payload)
        if not isinstance(response, dict) or "prompt_id" not in response:
            raise EngineError(f"engine rejected prompt: {response}")
        node_errors = response.get("node_errors")
        if node_errors:
            raise EngineError(f"engine node errors: {node_errors}", body=json.dumps(node_errors))
        return str(response["prompt_id"])

    def interrupt(self) -> None:
        self._request("POST", "/interrupt", payload={})

    def delete_queue_item(self, prompt_id: str) -> None:
        self._request("POST", "/queue", payload={"delete": [prompt_id]})

    def clear_queue(self) -> None:
        queue = self.get_queue()
        pending = [item[1] for item in queue.get("queue_pending", [])]
        if pending:
            self._request("POST", "/queue", payload={"delete": pending})

    def free(self, *, unload_models: bool = True, free_memory: bool = True) -> None:
        self._request(
            "POST",
            "/free",
            payload={"unload_models": unload_models, "free_memory": free_memory},
        )

    def _upload_file(self, field_name: str, path: str | os.PathLike, *, overwrite=True, image_type="input") -> dict:
        file_path = Path(path)
        boundary = f"----defooocus{uuid.uuid4().hex}"
        content = file_path.read_bytes()
        chunks: list[bytes] = []
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            f'Content-Disposition: form-data; name="image"; filename="{file_path.name}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n".encode()
        )
        chunks.append(content)
        chunks.append(f"\r\n--{boundary}\r\n".encode())
        for key, value in (
            ("overwrite", "true" if overwrite else "false"),
            ("type", image_type),
        ):
            chunks.append(
                f'Content-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
            )
        chunks.append(f"--{boundary}--\r\n".encode())
        body = b"".join(chunks)
        headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
        raw = self._request("POST", f"/upload/{field_name}", raw_body=body, headers=headers)
        return json.loads(raw.decode("utf-8"))

    def upload_image(self, path: str | os.PathLike, *, overwrite: bool = True, image_type: str = "input") -> dict:
        return self._upload_file("image", path, overwrite=overwrite, image_type=image_type)

    def upload_mask(self, path: str | os.PathLike, *, overwrite: bool = True) -> dict:
        return self._upload_file("mask", path, overwrite=overwrite, image_type="input")

    def view_image(self, filename: str, subfolder: str = "", folder_type: str = "output") -> bytes:
        query = parse.urlencode({"filename": filename, "subfolder": subfolder, "type": folder_type})
        return self._request("GET", f"/view?{query}")

    async def iter_events(self):
        import websockets

        async with websockets.connect(self.ws_url, max_size=None) as socket:
            async for message in socket:
                yield parse_message(message)

    def wait_ready(self, timeout: float = 30.0) -> dict:
        import time

        deadline = time.monotonic() + timeout
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                return self.get_system_stats()
            except EngineError as exc:
                last_error = exc
                time.sleep(0.25)
        raise EngineError(f"engine did not become ready within {timeout:g}s: {last_error}")
