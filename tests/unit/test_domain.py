import json
import random
from pathlib import Path

from domain.metadata import ImageMetadata, attach_png_metadata, parse_a1111, read_image_metadata
from domain.presets import list_presets, load_preset
from domain.styles import apply_styles, expand_wildcards, load_styles, load_wildcards, style_names


ROOT = Path(__file__).resolve().parents[2]


def test_load_styles_and_apply():
    styles = load_styles(ROOT / "sdxl_styles")
    names = style_names(styles)
    assert "Fooocus Enhance" in names
    positive, negative = apply_styles("a cat", ["Fooocus Enhance"], styles)
    assert "a cat" in positive
    assert negative


def test_apply_styles_disabled():
    styles = load_styles(ROOT / "sdxl_styles")
    assert apply_styles("a cat", ["Fooocus Enhance"], styles, disabled=True) == ("a cat", "")


def test_wildcards():
    wildcards = load_wildcards(ROOT / "wildcards")
    assert wildcards
    name = sorted(wildcards)[0]
    rng = random.Random(1)
    expanded = expand_wildcards(f"__{name}__ test", wildcards, rng)
    assert "__" not in expanded
    assert "test" in expanded


def test_presets():
    names = list_presets(ROOT / "presets")
    assert "default" in names
    assert "anime" in names
    light = load_preset(ROOT / "presets", "lightning")
    assert light.steps == 4
    assert light.aspect_ratio == (1024, 1024)


def test_metadata_fooocus_roundtrip(tmp_path):
    meta = ImageMetadata(
        prompt="a cat",
        negative_prompt="blurry",
        styles=["Fooocus Enhance"],
        params={"steps": 25, "seed": 42, "model": "test.safetensors", "width": 1024, "height": 1024},
    )
    restored = ImageMetadata.from_fooocus_json(meta.to_fooocus_json())
    assert restored.prompt == "a cat"
    assert restored.negative_prompt == "blurry"
    assert restored.styles == ["Fooocus Enhance"]
    assert restored.params["seed"] == 42


def test_metadata_a1111_roundtrip():
    raw = "a cat\nNegative prompt: blurry\nSteps: 25, Sampler: Euler, Seed: 42, Size: 1024x1024"
    meta = parse_a1111(raw)
    assert meta.prompt == "a cat"
    assert meta.negative_prompt == "blurry"
    assert meta.params["Steps"] == 25
    assert "Negative prompt: blurry" in meta.to_a1111()


def test_png_metadata_roundtrip():
    from io import BytesIO
    from PIL import Image

    image = Image.new("RGB", (2, 2), "red")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    meta = ImageMetadata(prompt="dog", negative_prompt="ugly", params={"seed": 7})
    with_metadata = attach_png_metadata(buffer.getvalue(), meta)
    restored = read_image_metadata(with_metadata)
    assert restored.prompt == "dog"
    assert restored.negative_prompt == "ugly"
    assert restored.params["seed"] == 7
