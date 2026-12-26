from __future__ import annotations

import json
from pathlib import Path
from urllib import request

PHOTOPEA_URL = "https://www.photopea.com/"


def load_online_links(paths: AppPaths) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {"demos": {}, "tools": {}}
    for key, filename in (("demos", "demos.json"), ("tools", "tools.json")):
        path = paths.online / filename
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            result[key] = {
                str(name): str(value[0])
                for name, value in data.items()
                if isinstance(value, list) and value
            }
    return result


def remove_background(input_path: str | Path, output_path: str | Path | None = None):
    from PIL import Image

    try:
        from rembg import remove
    except ImportError as exc:
        raise RuntimeError("rembg is not installed; run: pip install rembg") from exc
    image = Image.open(input_path)
    result = remove(image)
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        result.save(output_path)
        return str(output_path)
    return result


def translate_prompt(text: str) -> str:
    if not text:
        return text
    try:
        import translators
    except ImportError as exc:
        raise RuntimeError("translators is not installed; run: pip install translators") from exc
    try:
        return translators.translate_text(text, to_language="en")
    except Exception:
        return text


def fetch_url_text(url: str, timeout: float = 10.0) -> str:
    with request.urlopen(url, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")
