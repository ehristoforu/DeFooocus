from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from paths import AppPaths
from .client import EngineClient, EngineError


@dataclass(frozen=True)
class EngineLaunchConfig:
    engine_dir: Path
    python: str
    host: str
    port: int
    base_dir: Path
    extra_model_paths: Path
    output_dir: Path
    input_dir: Path
    temp_dir: Path
    user_dir: Path
    engine_args: tuple[str, ...] = field(default_factory=tuple)
    log_file: Path | None = None


def find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def write_extra_model_paths(paths: AppPaths, config_path: Path) -> Path:
    config_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["defooocus:", f"  base_path: {json.dumps(str(paths.root))}"]
    for folder, folder_path in paths.model_folders().items():
        relative = folder_path.relative_to(paths.root)
        lines.append(f"  {folder}: {json.dumps(str(relative))}")
    config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return config_path


def build_launch_config(
    paths: AppPaths,
    engine_args: list[str] | None = None,
    *,
    host: str = "127.0.0.1",
    port: int | None = None,
    python: str | None = None,
    log_file: Path | None = None,
) -> EngineLaunchConfig:
    paths.ensure_runtime()
    extra_config = write_extra_model_paths(paths, paths.engine_runtime / "extra_model_paths.yaml")
    return EngineLaunchConfig(
        engine_dir=paths.engine_dir,
        python=python or sys.executable,
        host=host,
        port=port if port is not None else find_free_port(host),
        base_dir=paths.engine_runtime,
        extra_model_paths=extra_config,
        output_dir=paths.engine_runtime / "output",
        input_dir=paths.engine_runtime / "input",
        temp_dir=paths.engine_runtime / "temp",
        user_dir=paths.engine_runtime / "user",
        engine_args=tuple(engine_args or ()),
        log_file=log_file,
    )


def build_command(config: EngineLaunchConfig) -> list[str]:
    return [
        config.python,
        str(config.engine_dir / "main.py"),
        "--listen",
        config.host,
        "--port",
        str(config.port),
        "--disable-auto-launch",
        "--base-directory",
        str(config.base_dir),
        "--extra-model-paths-config",
        str(config.extra_model_paths),
        "--output-directory",
        str(config.output_dir),
        "--input-directory",
        str(config.input_dir),
        "--temp-directory",
        str(config.temp_dir),
        "--user-directory",
        str(config.user_dir),
        *config.engine_args,
    ]


class EngineProcess:
    def __init__(self, config: EngineLaunchConfig):
        self.config = config
        self.client = EngineClient(config.host, config.port)
        self.process: subprocess.Popen | None = None
        self._log_handle = None

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(self) -> EngineClient:
        if self.running:
            return self.client
        main_script = self.config.engine_dir / "main.py"
        if not main_script.exists():
            raise EngineError(
                f"engine not found at {self.config.engine_dir}. Run: git submodule update --init"
            )
        if self.config.log_file is not None:
            self.config.log_file.parent.mkdir(parents=True, exist_ok=True)
            self._log_handle = open(self.config.log_file, "ab", buffering=0)
            stdout_target = self._log_handle
            stderr_target = subprocess.STDOUT
        else:
            stdout_target = subprocess.DEVNULL
            stderr_target = subprocess.DEVNULL
        try:
            self.process = subprocess.Popen(
                build_command(self.config),
                cwd=str(self.config.engine_dir),
                stdout=stdout_target,
                stderr=stderr_target,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
        except OSError as exc:
            raise EngineError(f"Failed to start engine: {exc}") from exc
        return self.client

    def wait_ready(self, timeout: float = 60.0) -> dict:
        deadline = time.monotonic() + timeout
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            if self.process is not None and self.process.poll() is not None:
                code = self.process.returncode
                raise EngineError(f"engine exited during startup with code {code}")
            try:
                return self.client.get_system_stats()
            except EngineError as exc:
                last_error = exc
                time.sleep(0.25)
        raise EngineError(f"engine did not become ready within {timeout:g}s: {last_error}")

    def stop(self, timeout: float = 10.0) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=timeout)
        self.process = None
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None
