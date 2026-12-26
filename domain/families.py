from __future__ import annotations

import json
from pathlib import Path
import re
import struct

SD15 = "sd15"
SDXL = "sdxl"
SD2 = "sd2"
FLUX = "flux"
SD3 = "sd3"
UNKNOWN = "unknown"


def read_safetensors_header(path: Path) -> dict:
    with open(path, "rb") as handle:
        raw_length = handle.read(8)
        if len(raw_length) != 8:
            raise ValueError("Not a safetensors file")
        length = struct.unpack("<Q", raw_length)[0]
        if length <= 0 or length > 512 * 1024 * 1024:
            raise ValueError("Invalid safetensors header length")
        return json.loads(handle.read(length))


def detect_checkpoint_family(path: str | Path) -> str:
    path = Path(path)
    try:
        header = read_safetensors_header(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return UNKNOWN
    keys = [key for key in header if key != "__metadata__"]
    if any("double_blocks." in key or "single_blocks." in key for key in keys):
        return FLUX
    if any("joint_blocks." in key for key in keys):
        return SD3
    context_dim = None
    for key in keys:
        if key.endswith("attn2.to_k.weight") and key.startswith("model.diffusion_model."):
            shape = header[key].get("shape") or []
            if len(shape) >= 2:
                context_dim = shape[1]
                break
    return {768: SD15, 1024: SD2, 2048: SDXL, 1280: SDXL}.get(context_dim, UNKNOWN)


def describe_lora(path: str | Path) -> dict:
    path = Path(path)
    info = {"formats": [], "family": UNKNOWN, "dora": False}
    try:
        header = read_safetensors_header(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return info
    keys = [key for key in header if key != "__metadata__"]

    def has(token: str) -> bool:
        return any(token in key for key in keys)

    def ends(*suffixes: str) -> bool:
        return any(key.endswith(suffixes) for key in keys)

    formats = []
    if has(".lora_down.") or has(".lora_up.") or has("lora_A") or has("lora_B"):
        formats.append("lora")
    if has(".hada_w1_a"):
        formats.append("loha")
    if has(".lokr_w"):
        formats.append("lokr")
    if ends(".a1.weight") and ends(".b1.weight"):
        formats.append("glora")
    if ends(".diff", ".diff_b"):
        formats.append("diff")
    info["formats"] = formats
    info["dora"] = has(".dora_scale") or has("lora_magnitude_vector")
    family = UNKNOWN
    if any("lora_te2_" in key or "text_encoder_2" in key for key in keys):
        family = SDXL
    if family == UNKNOWN:
        pattern = re.compile(r"attn2[._]to[._]k")
        for key in keys:
            if pattern.search(key) and key.endswith((".lora_down.weight", ".lora_A.weight", ".lora_A.default.weight", ".hada_w1_b")):
                shape = header[key].get("shape") or []
                if len(shape) >= 2:
                    family = {768: SD15, 1024: SD2, 2048: SDXL}.get(shape[1], UNKNOWN)
                    break
    if family == UNKNOWN and any(re.search(r"(down|up)_blocks_3", key) or re.search(r"(input|output)_blocks_(9|10|11)_", key) for key in keys):
        family = SD15
    if family == UNKNOWN and any(key.startswith("lora_te_") for key in keys):
        family = SD15
    info["family"] = family
    return info


def lora_compatible(lora_path: str | Path, model_family: str) -> bool:
    lora_family = describe_lora(lora_path)["family"]
    return lora_family == UNKNOWN or model_family == UNKNOWN or lora_family == model_family
