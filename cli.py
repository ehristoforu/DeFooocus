from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from version import __version__
from hardware import (
    MemoryProfile,
    build_engine_args,
    detect_hardware,
    discover_hardware_settings,
    hardware_report,
    resolve_profile,
)
from paths import AppPaths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="defooocus", description="DeFooocus Remastered")
    parser.add_argument("--version", action="version", version=f"DeFooocus Remastered {__version__}")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("doctor", help="Show hardware, memory profile, and engine status")
    args_parser = subparsers.add_parser("engine-args", help="Print resolved engine launch arguments")
    args_parser.add_argument("--profile", choices=[profile.value for profile in MemoryProfile])
    return parser


def command_doctor(paths: AppPaths) -> int:
    hardware = detect_hardware()
    settings = discover_hardware_settings(paths)
    profile = settings.device
    effective = resolve_profile(profile, hardware)
    print(hardware_report(hardware, profile))
    flags = build_engine_args(
        effective,
        hardware,
        reserve_vram_gb=settings.reserve_vram_gb,
        preview_method=settings.preview_method,
    )
    print(f"Engine args: {' '.join(flags) if flags else '(none)'}")
    print(f"Engine path: {paths.engine_dir}")
    print(f"Engine present: {'yes' if (paths.engine_dir / 'main.py').exists() else 'no'}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Config: {paths.config_file if paths.config_file.exists() else 'not found (defaults)'}")
    return 0


def command_engine_args(paths: AppPaths, profile_override: str | None) -> int:
    hardware = detect_hardware()
    settings = discover_hardware_settings(paths)
    profile = MemoryProfile(profile_override) if profile_override else settings.device
    effective = resolve_profile(profile, hardware)
    flags = build_engine_args(
        effective,
        hardware,
        reserve_vram_gb=settings.reserve_vram_gb,
        preview_method=settings.preview_method,
    )
    print(json.dumps({"profile": effective.value, "args": flags}))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = AppPaths.discover()
    if args.command == "doctor":
        return command_doctor(paths)
    if args.command == "engine-args":
        return command_engine_args(paths, args.profile)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
