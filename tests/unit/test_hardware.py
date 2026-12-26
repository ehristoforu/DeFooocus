import json

import pytest

from defooocus import hardware
from defooocus.hardware import (
    Backend,
    Device,
    Hardware,
    MemoryProfile,
    build_comfy_args,
    load_hardware_settings,
    resolve_profile,
)


def make_hardware(vram=None, ram=32.0, backend=Backend.CUDA):
    devices = () if backend == Backend.CPU else (Device(backend, "Test GPU", vram),)
    return Hardware(
        os_name="linux",
        arch="x86_64",
        cpu_name="Test CPU",
        cpu_count=8,
        ram_gb=ram,
        devices=devices,
    )


@pytest.mark.parametrize(
    ("vram", "expected"),
    [
        (None, MemoryProfile.NORMAL),
        (32.0, MemoryProfile.HIGH_VRAM),
        (12.0, MemoryProfile.NORMAL),
        (6.0, MemoryProfile.LOW_VRAM),
        (3.0, MemoryProfile.NO_VRAM),
    ],
)
def test_auto_profile_follows_vram(vram, expected):
    assert resolve_profile(MemoryProfile.AUTO, make_hardware(vram)) == expected


def test_cpu_only_hardware_always_resolves_cpu():
    hw = make_hardware(backend=Backend.CPU)
    assert resolve_profile(MemoryProfile.AUTO, hw) == MemoryProfile.CPU
    assert resolve_profile(MemoryProfile.HIGH_VRAM, hw) == MemoryProfile.CPU


def test_cpu_profile_forces_cpu():
    hw = make_hardware(24.0)
    assert resolve_profile(MemoryProfile.CPU, hw) == MemoryProfile.CPU


@pytest.mark.parametrize(
    ("profile", "flag"),
    [
        (MemoryProfile.HIGH_VRAM, "--highvram"),
        (MemoryProfile.LOW_VRAM, "--lowvram"),
        (MemoryProfile.NO_VRAM, "--novram"),
        (MemoryProfile.CPU, "--cpu"),
    ],
)
def test_profile_flags(profile, flag):
    args = build_comfy_args(profile, make_hardware(32.0), preview_method="none")
    assert flag in args


def test_normal_profile_has_no_memory_flag():
    args = build_comfy_args(MemoryProfile.NORMAL, make_hardware(32.0), preview_method="none")
    assert args == []


def test_low_ram_adds_cache_flags():
    args = build_comfy_args(MemoryProfile.NORMAL, make_hardware(12.0, ram=8.0), preview_method="auto")
    assert "--cache-none" in args
    assert "--disable-smart-memory" in args
    assert args[args.index("--preview-method") + 1] == "auto"


def test_reserve_vram_and_extra_args():
    args = build_comfy_args(
        MemoryProfile.LOW_VRAM,
        make_hardware(6.0, ram=32.0),
        reserve_vram_gb=1.5,
        preview_method="taesd",
        extra_args=["--disable-cuda-malloc"],
    )
    assert args[:1] == ["--lowvram"]
    assert args[args.index("--reserve-vram") + 1] == "1.5"
    assert args[-1] == "--disable-cuda-malloc"


def test_nvidia_detection(monkeypatch):
    monkeypatch.setattr(hardware, "_run_quiet", lambda command: "RTX 4090, 24564\nRTX 3060, 12288\n")
    devices = hardware._detect_nvidia()
    assert [device.name for device in devices] == ["RTX 4090", "RTX 3060"]
    assert devices[0].backend == Backend.CUDA
    assert devices[0].vram_gb == 24.0
    assert devices[1].index == 1


def test_nvidia_detection_handles_missing_tool(monkeypatch):
    monkeypatch.setattr(hardware, "_run_quiet", lambda command: None)
    assert hardware._detect_nvidia() == []


def test_load_hardware_settings(tmp_path):
    config = tmp_path / "config.txt"
    config.write_text(
        json.dumps(
            {
                "engine_memory_profile": "low-vram",
                "engine_reserve_vram_gb": 1.0,
                "engine_preview_method": "taesd",
            }
        ),
        encoding="utf-8",
    )
    settings = load_hardware_settings(config)
    assert settings.device == MemoryProfile.LOW_VRAM
    assert settings.reserve_vram_gb == 1.0
    assert settings.preview_method == "taesd"


def test_load_hardware_settings_invalid_values(tmp_path):
    config = tmp_path / "config.txt"
    config.write_text(
        json.dumps({"engine_memory_profile": "bogus", "engine_reserve_vram_gb": "x"}),
        encoding="utf-8",
    )
    settings = load_hardware_settings(config)
    assert settings.device == MemoryProfile.AUTO
    assert settings.reserve_vram_gb is None
