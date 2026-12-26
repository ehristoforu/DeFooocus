from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any

PARAMETERS_KEY = "parameters"
SCHEME_KEY = "fooocus_scheme"


@dataclass
class ImageMetadata:
    prompt: str = ""
    negative_prompt: str = ""
    styles: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    workflow: dict | None = None

    def to_fooocus_json(self) -> str:
        data = dict(self.params)
        data.update(
            {
                "prompt": self.prompt,
                "negative_prompt": self.negative_prompt,
                "styles": json.dumps(self.styles),
            }
        )
        if self.workflow is not None:
            data["workflow"] = self.workflow
        return json.dumps(data, ensure_ascii=False)

    @classmethod
    def from_fooocus_json(cls, raw: str) -> "ImageMetadata":
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("Metadata must be a JSON object")
        prompt = str(data.pop("prompt", ""))
        negative = str(data.pop("negative_prompt", ""))
        styles_raw = data.pop("styles", "[]")
        if isinstance(styles_raw, list):
            styles = [str(item) for item in styles_raw]
        else:
            try:
                loaded = json.loads(styles_raw)
                styles = [str(item) for item in loaded] if isinstance(loaded, list) else []
            except (json.JSONDecodeError, TypeError):
                styles = []
        workflow = data.pop("workflow", None)
        return cls(prompt=prompt, negative_prompt=negative, styles=styles, params=data, workflow=workflow)

    def to_a1111(self) -> str:
        lines = [self.prompt]
        if self.negative_prompt:
            lines.append(f"Negative prompt: {self.negative_prompt}")
        pairs = []
        known = {
            "steps": self.params.get("steps"),
            "sampler": self.params.get("sampler"),
            "schedule": self.params.get("scheduler"),
            "seed": self.params.get("seed"),
            "size": f"{self.params.get('width', 1024)}x{self.params.get('height', 1024)}",
            "cfg": self.params.get("guidance_scale", self.params.get("cfg")),
            "model": self.params.get("model"),
        }
        for key, value in known.items():
            if value is not None and value != "":
                pairs.append(f"{key}: {value}")
        if self.styles:
            pairs.append(f"styles: {', '.join(self.styles)}")
        lines.append(", ".join(pairs))
        return "\n".join(line for line in lines if line)


def attach_png_metadata(png_bytes: bytes, metadata: ImageMetadata) -> bytes:
    from io import BytesIO
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    image = Image.open(BytesIO(png_bytes))
    info = PngInfo()
    info.add_text(PARAMETERS_KEY, metadata.to_fooocus_json())
    info.add_text(SCHEME_KEY, "fooocus")
    output = BytesIO()
    image.save(output, format="PNG", pnginfo=info)
    return output.getvalue()


def read_image_metadata(path_or_bytes) -> ImageMetadata:
    from io import BytesIO
    from PIL import Image

    source = BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes
    with Image.open(source) as image:
        text = getattr(image, "text", {}) or {}
        if PARAMETERS_KEY in text:
            raw = text[PARAMETERS_KEY]
            try:
                return ImageMetadata.from_fooocus_json(raw)
            except (json.JSONDecodeError, ValueError):
                pass
            return parse_a1111(raw)
        if "prompt" in text or "workflow" in text:
            return ImageMetadata(
                prompt=str(text.get("prompt", "")),
                workflow=_parse_json(text.get("workflow")),
            )
    return ImageMetadata()


def parse_a1111(raw: str) -> ImageMetadata:
    lines = raw.strip().splitlines()
    prompt = lines[0] if lines else ""
    negative = ""
    params_line = ""
    for line in lines[1:]:
        if line.startswith("Negative prompt:"):
            negative = line[len("Negative prompt:") :].strip()
        else:
            params_line = line
    params: dict[str, Any] = {}
    for chunk in params_line.split(", "):
        if ": " not in chunk:
            continue
        key, value = chunk.split(": ", 1)
        try:
            value = int(value)
        except ValueError:
            try:
                value = float(value)
            except ValueError:
                pass
        params[key.strip()] = value
    return ImageMetadata(prompt=prompt, negative_prompt=negative, params=params)


def _parse_json(raw: str | None) -> dict | None:
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None
