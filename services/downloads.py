from __future__ import annotations

from pathlib import Path
from typing import Callable
from urllib import request

from domain.presets import Preset
from paths import AppPaths


def download_file(url: str, destination: Path, *, overwrite: bool = False, timeout: float = 60.0, progress: Callable[[int, int | None], None] | None = None) -> Path:
    destination = Path(destination)
    if destination.exists() and not overwrite:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    with request.urlopen(url, timeout=timeout) as response:
        total_header = response.headers.get("Content-Length")
        total = int(total_header) if total_header and total_header.isdigit() else None
        downloaded = 0
        with open(partial, "wb") as handle:
            while True:
                chunk = response.read(1024 * 256)
                if not chunk:
                    break
                handle.write(chunk)
                downloaded += len(chunk)
                if progress:
                    progress(downloaded, total)
    partial.replace(destination)
    return destination


def download_preset_models(paths: AppPaths, preset: Preset, *, overwrite: bool = False) -> list[Path]:
    downloads = [
        ("checkpoint_downloads", paths.models / "checkpoints"),
        ("lora_downloads", paths.models / "loras"),
        ("embeddings_downloads", paths.models / "embeddings"),
    ]
    saved: list[Path] = []
    for key, folder in downloads:
        mapping = preset.values.get(key)
        if not isinstance(mapping, dict):
            continue
        for filename, url in mapping.items():
            if isinstance(url, str) and url:
                saved.append(download_file(url, folder / filename, overwrite=overwrite))
    return saved
