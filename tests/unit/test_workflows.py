from pathlib import Path

from engine.workflows.catalog import TemplateCatalog
from engine.workflows.generic import build_checkpoint_graph
from engine.workflows.semantics import classify_input
from engine.workflows.blueprints import TemplateInput


ROOT = Path(__file__).resolve().parents[2]


def test_catalog_all_templates_and_roles():
    catalog = TemplateCatalog.from_directory(ROOT / "vendor" / "ComfyUI" / "blueprints")
    assert len(catalog.names()) >= 100
    flux = catalog.get("Text to Image (Flux.1 Dev)")
    assert flux.media == "image"
    assert flux.roles["prompt"]
    assert flux.roles["model"]
    assert "seed" in flux.roles
    video_names = catalog.by_media("video")
    assert video_names
    assert "Text to Video (Wan 2.2)" in video_names
    assert catalog.search("flux")


def test_semantics_classification():
    assert classify_input(TemplateInput("text", "prompt", "STRING")) == "prompt"
    assert classify_input(TemplateInput("negative", "negative_prompt", "STRING")) == "negative_prompt"
    assert classify_input(TemplateInput("width", "width", "INT")) == "width"
    assert classify_input(TemplateInput("noise_seed", "noise_seed", "INT")) == "seed"
    assert classify_input(TemplateInput("input", "first_frame", "IMAGE")) == "image"
    assert classify_input(TemplateInput("mask", "mask", "MASK")) == "mask"
    assert classify_input(TemplateInput("unet_name", "unet_name", "COMBO")) == "model"


def test_build_checkpoint_graph():
    graph = build_checkpoint_graph(
        "model.safetensors",
        "a cat",
        "ugly",
        width=512,
        height=768,
        seed=42,
        steps=10,
        cfg=5.0,
        loras=[("lora.safetensors", 0.7)],
    )
    classes = {node["class_type"] for node in graph.values()}
    assert {"CheckpointLoaderSimple", "CLIPTextEncode", "EmptyLatentImage", "LoraLoader", "KSampler", "VAEDecode", "SaveImage"} <= classes
    ksampler = next(node for node in graph.values() if node["class_type"] == "KSampler")
    assert ksampler["inputs"]["seed"] == 42
    assert ksampler["inputs"]["steps"] == 10
    latent = next(node for node in graph.values() if node["class_type"] == "EmptyLatentImage")
    assert latent["inputs"]["width"] == 512
    lora = next(node for node in graph.values() if node["class_type"] == "LoraLoader")
    assert lora["inputs"]["lora_name"] == "lora.safetensors"
    assert ksampler["inputs"]["model"] == [next(k for k, v in graph.items() if v is lora), 0]


def test_img2img_graph():
    graph = build_checkpoint_graph("m.safetensors", "cat", init_image="in.png", denoise=0.5)
    classes = {node["class_type"] for node in graph.values()}
    assert {"LoadImage", "ImageScale", "VAEEncode", "KSampler"} <= classes
    ksampler = next(node for node in graph.values() if node["class_type"] == "KSampler")
    assert ksampler["inputs"]["denoise"] == 0.5
    assert "latent_image" in ksampler["inputs"]


def test_inpaint_graph():
    graph = build_checkpoint_graph("m.safetensors", "cat", init_image="in.png", mask_image="mask.png")
    classes = {node["class_type"] for node in graph.values()}
    assert {"LoadImage", "LoadImageMask", "MaskToImage", "ImageToMask", "VAEEncodeForInpaint"} <= classes
