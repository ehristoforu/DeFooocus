import json
from pathlib import Path
import struct

from domain.catalog import ModelCatalog
from domain.families import detect_checkpoint_family, describe_lora, lora_compatible
from engine.client import EngineError
from paths import AppPaths


def write_safetensors(path: Path, header: dict) -> None:
    payload = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(payload)) + payload + b"\0" * 8)


def test_detect_checkpoint_family(tmp_path):
    sdxl = tmp_path / "sdxl.safetensors"
    write_safetensors(
        sdxl,
        {
            "model.diffusion_model.input_blocks.0.0.weight": {"dtype": "F16", "shape": [320, 4, 3, 3], "data_offsets": [0, 0]},
            "model.diffusion_model.output_blocks.0.0.attn2.to_k.weight": {"dtype": "F16", "shape": [640, 2048], "data_offsets": [0, 0]},
        },
    )
    assert detect_checkpoint_family(sdxl) == "sdxl"
    sd15 = tmp_path / "sd15.safetensors"
    write_safetensors(
        sd15,
        {"model.diffusion_model.input_blocks.0.0.weight": {"shape": [320, 4, 3, 3]}, "model.diffusion_model.output_blocks.0.0.attn2.to_k.weight": {"shape": [640, 768]}},
    )
    assert detect_checkpoint_family(sd15) == "sd15"
    flux = tmp_path / "flux.safetensors"
    write_safetensors(flux, {"double_blocks.0.img_attn.qkv.weight": {"shape": [1, 1]}})
    assert detect_checkpoint_family(flux) == "flux"
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(b"xx")
    assert detect_checkpoint_family(bad) == "unknown"


def test_describe_lora(tmp_path):
    path = tmp_path / "lora.safetensors"
    write_safetensors(
        path,
        {
            "lora_te2_text_model_encoder_layers_0_self_attn.q_proj.lora_down.weight": {"shape": [8, 2048]},
            "lora_te2_text_model_encoder_layers_0_self_attn.q_proj.lora_up.weight": {"shape": [2048, 8]},
            "lora_te2_text_model_encoder_layers_0_self_attn.q_proj.dora_scale": {"shape": [2048]},
        },
    )
    info = describe_lora(path)
    assert "lora" in info["formats"]
    assert info["dora"] is True
    assert info["family"] == "sdxl"
    assert lora_compatible(path, "sdxl")
    assert not lora_compatible(path, "sd15")


class FakeModelsClient:
    def __init__(self, fail=False):
        self.fail = fail

    def list_model_folders(self):
        if self.fail:
            raise EngineError("offline")
        return ["checkpoints", "loras"]

    def get_models(self, folder):
        if folder == "checkpoints":
            return ["remote.safetensors"]
        return []


def test_model_catalog_remote_and_local(tmp_path):
    paths = AppPaths(tmp_path)
    local = tmp_path / "models" / "checkpoints" / "local.safetensors"
    local.parent.mkdir(parents=True)
    local.write_bytes(b"x")
    catalog = ModelCatalog(paths, FakeModelsClient())
    models = catalog.refresh()
    assert "remote.safetensors" in models["checkpoints"]
    assert "local.safetensors" in models["checkpoints"]
    assert catalog.search("checkpoints", "LOCAL") == ["local.safetensors"]


def test_model_catalog_falls_back_on_engine_error(tmp_path):
    paths = AppPaths(tmp_path)
    model = tmp_path / "models" / "loras" / "style.safetensors"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"x")
    catalog = ModelCatalog(paths, FakeModelsClient(fail=True))
    assert catalog.list("loras") == ["style.safetensors"]


def test_online_links_and_photopea(tmp_path):
    from services.tools import PHOTOPEA_URL, load_online_links

    paths = AppPaths(tmp_path)
    paths.online.mkdir()
    (paths.online / "demos.json").write_text(json.dumps({"Demo": ["https://example.com"]}), encoding="utf-8")
    (paths.online / "tools.json").write_text(json.dumps({"Tool": ["https://example.com/tool"]}), encoding="utf-8")
    links = load_online_links(paths)
    assert links["demos"]["Demo"] == "https://example.com"
    assert links["tools"]["Tool"] == "https://example.com/tool"
    assert PHOTOPEA_URL.startswith("https://")
