from __future__ import annotations

from .blueprints import TemplateInput

ROLES = (
    "negative_prompt",
    "prompt",
    "width",
    "height",
    "seed",
    "steps",
    "cfg",
    "denoise",
    "sampler",
    "scheduler",
    "model",
    "clip",
    "vae",
    "image",
    "mask",
    "video",
    "duration",
    "fps",
    "batch",
    "parameter",
)


def classify_input(item: TemplateInput) -> str:
    name = item.name.lower()
    label = item.label.lower()
    type_name = item.type.upper()

    if "MASK" in type_name or "mask" in name or "mask" in label:
        return "mask"
    if "VIDEO" in type_name:
        return "video"
    if "IMAGE" in type_name or name in ("image", "input", "input_image") or "image" in label:
        return "image"
    if "negative" in name or "negative" in label:
        return "negative_prompt"
    if name in ("text", "prompt", "positive", "value") or "prompt" in label or "prompt" in name:
        return "prompt"
    if name in ("width", "height"):
        return name
    if "seed" in name:
        return "seed"
    if name in ("steps", "value_1") and ("step" in name or "step" in label):
        return "steps"
    if "step" in name or "step" in label:
        return "steps"
    if name in ("cfg", "cfg_scale", "guidance", "guidance_scale") or "cfg" in label or "guidance" in label:
        return "cfg"
    if "denoise" in name or "denoise" in label:
        return "denoise"
    if "sampler" in name:
        return "sampler"
    if "scheduler" in name or "sigmas" in name:
        return "scheduler"
    if name in ("model", "unet_name", "checkpoint", "ckpt_name") or "unet" in name or "checkpoint" in label:
        return "model"
    if "clip" in name or "t5" in name or "text_encoder" in name:
        return "clip"
    if "vae" in name:
        return "vae"
    if name in ("length", "frames", "frame_count", "duration") or "duration" in label:
        return "duration"
    if "fps" in name or "frame_rate" in name:
        return "fps"
    if "batch" in name:
        return "batch"
    return "parameter"


def classify_inputs(inputs: list[TemplateInput]) -> dict[str, list[str]]:
    roles: dict[str, list[str]] = {}
    for item in inputs:
        role = classify_input(item)
        roles.setdefault(role, []).append(item.name)
    return roles
