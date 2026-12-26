from pathlib import Path

from engine.comfy.process import (
    build_command,
    build_launch_config,
    write_extra_model_paths,
)
from paths import AppPaths


def test_extra_model_paths_maps_all_model_folders(tmp_path):
    paths = AppPaths(tmp_path)
    config = write_extra_model_paths(paths, paths.comfy_runtime / "extra_model_paths.yaml")
    content = config.read_text(encoding="utf-8")
    assert "base_path:" in content
    assert 'checkpoints: "models/checkpoints"' in content
    assert 'diffusion_models: "models/unet"' in content
    assert 'text_encoders: "models/clip"' in content
    assert 'loras: "models/loras"' in content


def test_build_launch_config_creates_runtime_dirs(tmp_path):
    paths = AppPaths(tmp_path)
    config = build_launch_config(paths, ["--lowvram"], port=9999, python="/usr/bin/python3")
    assert config.port == 9999
    assert config.python == "/usr/bin/python3"
    assert config.engine_args == ("--lowvram",)
    assert (paths.comfy_runtime / "input").is_dir()
    assert (paths.comfy_runtime / "output").is_dir()
    assert config.extra_model_paths.exists()


def test_build_command_includes_engine_args(tmp_path):
    paths = AppPaths(tmp_path)
    config = build_launch_config(paths, ["--lowvram", "--cache-none"], port=9999, python="/usr/bin/python3")
    command = build_command(config)
    assert command[:3] == ["/usr/bin/python3", str(paths.comfy_dir / "main.py"), "--listen"]
    assert command[command.index("--port") + 1] == "9999"
    assert "--disable-auto-launch" in command
    assert "--extra-model-paths-config" in command
    assert command[-2:] == ["--lowvram", "--cache-none"]


def test_paths_discover_with_env(tmp_path, monkeypatch):
    monkeypatch.setenv("DEFOOOCUS_ROOT", str(tmp_path))
    paths = AppPaths.discover()
    assert paths.root == tmp_path.resolve()
    paths.ensure_runtime()
    assert (tmp_path / "runtime" / "comfyui").is_dir()


def test_paths_discover_default_root(monkeypatch):
    monkeypatch.delenv("DEFOOOCUS_ROOT", raising=False)
    paths = AppPaths.discover()
    assert (paths.root / "vendor" / "ComfyUI" / "main.py").exists()
