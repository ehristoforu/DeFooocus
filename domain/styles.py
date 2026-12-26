from __future__ import annotations

import json
from pathlib import Path
import random
import re

WILDCARD_PATTERN = re.compile(r"__([\w\-]+)__")


def load_styles(directory: Path) -> list[dict]:
    styles: list[dict] = []
    if not directory.is_dir():
        return styles
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, list):
            styles.extend(item for item in data if isinstance(item, dict) and item.get("name"))
    return styles


def style_names(styles: list[dict]) -> list[str]:
    return [item["name"] for item in styles]


def apply_styles(prompt: str, selected: list[str], styles: list[dict], disabled: bool = False) -> tuple[str, str]:
    if disabled or not selected:
        return prompt, ""
    by_name = {item["name"]: item for item in styles}
    positive: list[str] = []
    negative: list[str] = []
    for name in selected:
        item = by_name.get(name)
        if not item:
            continue
        template = item.get("prompt")
        if template:
            positive.append(template.format(prompt=prompt) if "{prompt}" in template else f"{prompt}, {template}")
        neg = item.get("negative_prompt")
        if neg:
            negative.append(neg)
    result_positive = positive[-1] if positive else prompt
    return result_positive, ", ".join(negative)


def load_wildcards(directory: Path) -> dict[str, list[str]]:
    values: dict[str, list[str]] = {}
    if not directory.is_dir():
        return values
    for path in sorted(directory.glob("*.txt")):
        try:
            lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        except OSError:
            continue
        if lines:
            values[path.stem] = lines
    return values


def expand_wildcards(text: str, wildcards: dict[str, list[str]], rng: random.Random | None = None) -> str:
    generator = rng or random
    return WILDCARD_PATTERN.sub(
        lambda match: generator.choice(wildcards[match.group(1)]) if match.group(1) in wildcards else match.group(0),
        text,
    )
