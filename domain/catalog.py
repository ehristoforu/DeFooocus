from __future__ import annotations

from pathlib import Path

from domain.families import detect_checkpoint_family
from engine.client import EngineError
from paths import AppPaths

MODEL_EXTENSIONS = {".ckpt", ".pt", ".pt2", ".bin", ".pth", ".safetensors", ".pkl", ".sft"}


class ModelCatalog:
    def __init__(self, paths: AppPaths, client=None):
        self.paths = paths
        self.client = client
        self._models: dict[str, list[str]] | None = None

    def refresh(self) -> dict[str, list[str]]:
        folders: dict[str, list[str]] = {}
        if self.client is not None:
            try:
                names = self.client.list_model_folders()
                for folder in names:
                    try:
                        folders[folder] = list(self.client.get_models(folder))
                    except EngineError:
                        folders[folder] = []
            except EngineError:
                folders = {}
        for folder, local_path in self.paths.model_folders().items():
            entries = folders.setdefault(folder, [])
            if local_path.is_dir():
                for path in sorted(local_path.rglob("*")):
                    if path.is_file() and path.suffix.lower() in MODEL_EXTENSIONS and not path.name.startswith("put_"):
                        relative = str(path.relative_to(local_path)).replace("\\", "/")
                        if relative not in entries:
                            entries.append(relative)
                    elif path.is_dir() and path.name.endswith(".safetensors"):
                        entries.append(str(path.relative_to(local_path)).replace("\\", "/"))
        self._models = folders
        return folders

    @property
    def models(self) -> dict[str, list[str]]:
        return self._models if self._models is not None else self.refresh()

    def list(self, folder: str) -> list[str]:
        return list(self.models.get(folder, []))

    def search(self, folder: str, query: str) -> list[str]:
        needle = query.strip().lower()
        return [name for name in self.list(folder) if not needle or needle in name.lower()]

    def checkpoint_families(self) -> dict[str, str]:
        result = {}
        root = self.paths.model_folders()["checkpoints"]
        for name in self.list("checkpoints"):
            path = root / name
            result[name] = detect_checkpoint_family(path) if path.exists() else "unknown"
        return result
