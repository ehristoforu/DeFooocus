from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "default_model": "FluentlyXL-v4.safetensors",
    "default_refiner": "None",
    "default_refiner_switch": 0.5,
    "default_cfg_scale": 4.0,
    "default_sampler": "dpmpp_2m_sde",
    "default_scheduler": "karras",
    "default_prompt": "",
    "default_prompt_negative": "",
    "default_styles": ["Fooocus V2", "Fooocus Enhance", "Fooocus Sharp"],
    "default_aspect_ratio": "1152*896",
    "default_overwrite_step": -1,
    "default_image_number": 1,
    "default_performance": "Speed",
    "checkpoint_downloads": {},
    "lora_downloads": {},
}


@dataclass
class Preset:
    name: str
    values: dict[str, Any] = field(default_factory=dict)

    @property
    def model(self) -> str:
        return str(self.values.get("default_model", DEFAULTS["default_model"]))

    @property
    def refiner(self) -> str:
        return str(self.values.get("default_refiner", "None"))

    @property
    def styles(self) -> list[str]:
        value = self.values.get("default_styles", DEFAULTS["default_styles"])
        return list(value) if isinstance(value, list) else []

    @property
    def aspect_ratio(self) -> tuple[int, int]:
        raw = str(self.values.get("default_aspect_ratio", DEFAULTS["default_aspect_ratio"]))
        try:
            width, height = raw.replace("x", "*").split("*")
            return int(width), int(height)
        except (ValueError, AttributeError):
            return 1024, 1024

    @property
    def steps(self) -> int:
        forced = self.values.get("default_overwrite_step", -1)
        if isinstance(forced, int) and forced > 0:
            return forced
        return {"Quality": 45, "Speed": 25, "Extreme Speed": 8}.get(
            str(self.values.get("default_performance", "Speed")), 25
        )


def list_presets(directory: Path) -> list[str]:
    if not directory.is_dir():
        return []
    return sorted(path.stem for path in directory.glob("*.json"))


def load_preset(directory: Path, name: str) -> Preset:
    values = dict(DEFAULTS)
    if name not in ("initial", "default"):
        path = directory / f"{name}.json"
    else:
        path = directory / "default.json"
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                values.update(data)
        except (OSError, json.JSONDecodeError):
            pass
    elif name not in ("initial", "default"):
        raise FileNotFoundError(f"Preset not found: {name}")
    return Preset(name=name, values=values)
