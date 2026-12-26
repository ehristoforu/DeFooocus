from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class TaskMode(str, Enum):
    TXT2IMG = "txt2img"
    IMG2IMG = "img2img"
    INPAINT = "inpaint"
    UPSCALE = "upscale"
    VIDEO = "video"
    CUSTOM = "custom"


@dataclass
class MediaInput:
    path: Path
    role: str = "image"


@dataclass
class GenerationRequest:
    prompt: str = ""
    negative_prompt: str = ""
    styles: list[str] = field(default_factory=list)
    mode: TaskMode = TaskMode.TXT2IMG
    template: str | None = None
    template_params: dict[str, Any] = field(default_factory=dict)
    model: str = ""
    refiner: str = "None"
    loras: list[tuple[str, float]] = field(default_factory=list)
    width: int = 1024
    height: int = 1024
    steps: int = 25
    cfg: float = 4.0
    sampler: str = "dpmpp_2m_sde"
    scheduler: str = "karras"
    denoise: float = 1.0
    seed: int = -1
    batch: int = 1
    media: list[MediaInput] = field(default_factory=list)
    init_image: Path | None = None
    mask_image: Path | None = None
    extra: dict[str, Any] = field(default_factory=dict)
