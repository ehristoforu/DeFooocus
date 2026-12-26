from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
from pathlib import Path

from defooocus.paths import AppPaths


class Backend(str, Enum):
    CUDA = "cuda"
    ROCM = "rocm"
    XPU = "xpu"
    MPS = "mps"
    CPU = "cpu"


class MemoryProfile(str, Enum):
    AUTO = "auto"
    HIGH_VRAM = "high-vram"
    NORMAL = "normal"
    LOW_VRAM = "low-vram"
    NO_VRAM = "no-vram"
    CPU = "cpu"


@dataclass(frozen=True)
class Device:
    backend: Backend
    name: str
    vram_gb: float | None = None
    index: int = 0


@dataclass(frozen=True)
class Hardware:
    os_name: str
    arch: str
    cpu_name: str
    cpu_count: int
    ram_gb: float
    devices: tuple[Device, ...] = field(default_factory=tuple)

    @property
    def primary(self) -> Device:
        for device in self.devices:
            if device.backend != Backend.CPU:
                return device
        return Device(Backend.CPU, self.cpu_name)

    def is_low_ram(self, threshold_gb: float = 16.0) -> bool:
        return self.ram_gb < threshold_gb


LOW_VRAM_LIMIT_GB = 8.0
TINY_VRAM_LIMIT_GB = 4.0
HIGH_VRAM_LIMIT_GB = 24.0
LOW_RAM_LIMIT_GB = 16.0


def resolve_profile(requested: MemoryProfile, hardware: Hardware) -> MemoryProfile:
    primary = hardware.primary
    if requested == MemoryProfile.CPU:
        return MemoryProfile.CPU
    if primary.backend == Backend.CPU:
        return MemoryProfile.CPU
    if requested != MemoryProfile.AUTO:
        return requested
    if primary.backend == Backend.MPS or primary.vram_gb is None:
        return MemoryProfile.NORMAL
    if primary.vram_gb < TINY_VRAM_LIMIT_GB:
        return MemoryProfile.NO_VRAM
    if primary.vram_gb < LOW_VRAM_LIMIT_GB:
        return MemoryProfile.LOW_VRAM
    if primary.vram_gb >= HIGH_VRAM_LIMIT_GB:
        return MemoryProfile.HIGH_VRAM
    return MemoryProfile.NORMAL


PROFILE_FLAGS = {
    MemoryProfile.HIGH_VRAM: ["--highvram"],
    MemoryProfile.NORMAL: [],
    MemoryProfile.LOW_VRAM: ["--lowvram"],
    MemoryProfile.NO_VRAM: ["--novram"],
    MemoryProfile.CPU: ["--cpu"],
}


def build_comfy_args(
    profile: MemoryProfile,
    hardware: Hardware,
    *,
    reserve_vram_gb: float | None = None,
    preview_method: str = "auto",
    extra_args: list[str] | None = None,
) -> list[str]:
    args = [*PROFILE_FLAGS[profile]]
    if hardware.is_low_ram(LOW_RAM_LIMIT_GB):
        args.extend(["--cache-none", "--disable-smart-memory"])
    if reserve_vram_gb is not None and reserve_vram_gb >= 0:
        args.extend(["--reserve-vram", f"{reserve_vram_gb:g}"])
    if preview_method and preview_method != "none":
        args.extend(["--preview-method", preview_method])
    if extra_args:
        args.extend(extra_args)
    return args


def _run_quiet(command: list[str], timeout: float = 5.0) -> str | None:
    import subprocess

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def _detect_nvidia() -> list[Device]:
    output = _run_quiet(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    if not output:
        return []
    devices = []
    for index, line in enumerate(output.splitlines()):
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            memory_mb = float(parts[1])
        except ValueError:
            memory_mb = 0.0
        devices.append(
            Device(
                backend=Backend.CUDA,
                name=parts[0],
                vram_gb=round(memory_mb / 1024.0, 1) if memory_mb > 0 else None,
                index=index,
            )
        )
    return devices


def _detect_torch_devices() -> list[Device]:
    try:
        import torch
    except Exception:
        return []
    try:
        hip = getattr(torch.version, "hip", None)
        if torch.cuda.is_available():
            backend = Backend.ROCM if hip else Backend.CUDA
            devices = []
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                devices.append(
                    Device(
                        backend=backend,
                        name=props.name,
                        vram_gb=round(props.total_memory / 1024**3, 1),
                        index=index,
                    )
                )
            return devices
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and xpu.is_available():
            devices = []
            for index in range(xpu.device_count()):
                props = xpu.get_device_properties(index)
                memory = getattr(props, "total_memory", None)
                devices.append(
                    Device(
                        backend=Backend.XPU,
                        name=getattr(props, "name", f"Intel XPU {index}"),
                        vram_gb=round(memory / 1024**3, 1) if memory else None,
                        index=index,
                    )
                )
            return devices
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return [Device(Backend.MPS, "Apple MPS", None, 0)]
    except Exception:
        return []
    return []


def _read_ram_gb() -> float:
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1024 / 1024, 1)
    except OSError:
        pass
    try:
        import psutil

        return round(psutil.virtual_memory().total / 1024**3, 1)
    except Exception:
        return 0.0


def _read_cpu_name() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform

    return platform.processor() or platform.machine()


def detect_hardware() -> Hardware:
    import os
    import platform

    devices = _detect_nvidia()
    if not devices:
        devices = _detect_torch_devices()
    return Hardware(
        os_name=platform.system().lower(),
        arch=platform.machine(),
        cpu_name=_read_cpu_name(),
        cpu_count=os.cpu_count() or 1,
        ram_gb=_read_ram_gb(),
        devices=tuple(devices),
    )


def hardware_report(
    hardware: Hardware,
    profile: MemoryProfile,
    settings: "HardwareSettings | None" = None,
) -> str:
    effective = resolve_profile(profile, hardware)
    primary = hardware.primary
    lines = [
        f"CPU: {hardware.cpu_name} ({hardware.cpu_count} threads)",
        f"RAM: {hardware.ram_gb:g} GB",
        f"Device: {primary.backend.value} / {primary.name}",
        f"VRAM: {primary.vram_gb if primary.vram_gb is not None else 'n/a'} GB",
        f"Memory profile: {profile.value} -> {effective.value}",
    ]
    if hardware.is_low_ram():
        lines.append("Low-RAM optimizations: enabled (--cache-none, --disable-smart-memory)")
    return "\n".join(lines)


@dataclass(frozen=True)
class HardwareSettings:
    device: MemoryProfile = MemoryProfile.AUTO
    reserve_vram_gb: float | None = None
    preview_method: str = "auto"


def load_hardware_settings(path: Path) -> HardwareSettings:
    raw: dict = {}
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw = {}
    requested = raw.get("engine_memory_profile", "auto")
    try:
        profile = MemoryProfile(requested)
    except ValueError:
        profile = MemoryProfile.AUTO
    reserve = raw.get("engine_reserve_vram_gb")
    try:
        reserve_value = float(reserve) if reserve is not None and float(reserve) >= 0 else None
    except (TypeError, ValueError):
        reserve_value = None
    preview = raw.get("engine_preview_method", "auto")
    return HardwareSettings(
        device=profile,
        reserve_vram_gb=reserve_value,
        preview_method=str(preview),
    )


def discover_hardware_settings(paths: AppPaths) -> HardwareSettings:
    return load_hardware_settings(paths.config_file)
