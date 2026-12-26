from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from version import __version__
from domain.request import GenerationRequest
from engine.workflows.catalog import TemplateCatalog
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
    templates_parser = subparsers.add_parser("templates", help="List workflow templates")
    templates_parser.add_argument("--media", help="Filter by media type")
    templates_parser.add_argument("--search", default="", help="Search template names")
    run_parser = subparsers.add_parser("run", help="Launch the web interface")
    run_parser.add_argument("--host", default="127.0.0.1")
    run_parser.add_argument("--port", type=int, default=7865)
    run_parser.add_argument("--share", action="store_true")
    run_parser.add_argument("--preset", default="default")
    run_parser.add_argument("--inbrowser", action="store_true")
    generate_parser = subparsers.add_parser("generate", help="Generate an image from the command line")
    generate_parser.add_argument("--prompt", required=True)
    generate_parser.add_argument("--negative", default="")
    generate_parser.add_argument("--template", default="")
    generate_parser.add_argument("--model", default="")
    generate_parser.add_argument("--width", type=int, default=1024)
    generate_parser.add_argument("--height", type=int, default=1024)
    generate_parser.add_argument("--steps", type=int, default=25)
    generate_parser.add_argument("--cfg", type=float, default=4.0)
    generate_parser.add_argument("--seed", type=int, default=-1)
    generate_parser.add_argument("--batch", type=int, default=1)
    engine_check = subparsers.add_parser("engine-check", help="Start the engine, print stats, and stop it")
    engine_check.add_argument("--timeout", type=float, default=120.0)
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
    if args.command == "templates":
        catalog = TemplateCatalog.from_directory(paths.engine_dir / "blueprints")
        names = catalog.by_media(args.media) if args.media else catalog.search(args.search)
        for name in names:
            print(name)
        return 0
    if args.command == "run":
        import os

        os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
        from ui.app import AppRuntime, build_ui

        runtime = AppRuntime(paths)
        demo = build_ui(runtime, preset_name=args.preset)
        try:
            demo.queue().launch(
                server_name=args.host,
                server_port=args.port,
                share=args.share,
                inbrowser=args.inbrowser,
                show_error=True,
            )
        finally:
            runtime.stop_engine()
        return 0
    if args.command == "generate":
        from domain.request import GenerationRequest
        from services.generation import GenerationService
        from services.jobs import JobService
        from engine.process import EngineProcess, build_launch_config

        hardware = detect_hardware()
        settings = discover_hardware_settings(paths)
        profile = resolve_profile(settings.device, hardware)
        engine_args = build_engine_args(
            profile,
            hardware,
            reserve_vram_gb=settings.reserve_vram_gb,
            preview_method=settings.preview_method,
        )
        process = EngineProcess(
            build_launch_config(paths, engine_args, log_file=paths.runtime / "engine.log")
        )
        try:
            process.start()
            process.wait_ready(timeout=120.0)
            service = GenerationService(
                paths,
                JobService(process.client),
                TemplateCatalog.from_directory(paths.engine_dir / "blueprints"),
            )
            request = GenerationRequest(
                prompt=args.prompt,
                negative_prompt=args.negative,
                template=args.template or None,
                model=args.model,
                width=args.width,
                height=args.height,
                steps=args.steps,
                cfg=args.cfg,
                seed=args.seed,
                batch=args.batch,
            )
            resolved = service.resolve(request)
            job = service.jobs.submit(resolved.graph)
            service.jobs.run(job)
            if job.status.value != "succeeded":
                print(f"Generation failed: {job.error or job.status.value}", file=sys.stderr)
                return 1
            saved = service.save_outputs(job, resolved, process.client)
            for path in saved:
                print(path)
            return 0
        finally:
            process.stop()
    if args.command == "engine-check":
        from engine.process import EngineProcess, build_launch_config

        hardware = detect_hardware()
        settings = discover_hardware_settings(paths)
        profile = resolve_profile(settings.device, hardware)
        engine_args = build_engine_args(
            profile,
            hardware,
            reserve_vram_gb=settings.reserve_vram_gb,
            preview_method=settings.preview_method,
        )
        process = EngineProcess(
            build_launch_config(paths, engine_args, log_file=paths.runtime / "engine.log")
        )
        try:
            process.start()
            stats = process.wait_ready(timeout=args.timeout)
            print(json.dumps(stats, ensure_ascii=False))
            return 0
        except Exception as exc:
            print(f"Engine check failed: {exc}", file=sys.stderr)
            return 1
        finally:
            process.stop()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
