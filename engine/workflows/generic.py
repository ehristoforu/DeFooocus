from __future__ import annotations

from typing import Iterable


def build_checkpoint_graph(
    checkpoint: str,
    prompt: str,
    negative_prompt: str = "",
    *,
    width: int = 1024,
    height: int = 1024,
    steps: int = 25,
    cfg: float = 7.0,
    sampler: str = "dpmpp_2m",
    scheduler: str = "karras",
    seed: int = 0,
    batch: int = 1,
    denoise: float = 1.0,
    loras: Iterable[tuple[str, float]] = (),
    filename_prefix: str = "DeFooocus",
) -> dict[str, dict]:
    graph: dict[str, dict] = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt, "clip": ["1", 1]}},
        "4": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": width, "height": height, "batch_size": batch},
        },
    }
    model_ref: list = ["1", 0]
    clip_ref: list = ["1", 1]
    next_id = 5
    for name, strength in loras:
        node_id = str(next_id)
        next_id += 1
        graph[node_id] = {
            "class_type": "LoraLoader",
            "inputs": {
                "lora_name": name,
                "strength_model": strength,
                "strength_clip": strength,
                "model": model_ref,
                "clip": clip_ref,
            },
        }
        model_ref = [node_id, 0]
        clip_ref = [node_id, 1]
    graph["2"]["inputs"]["clip"] = clip_ref
    graph["3"]["inputs"]["clip"] = clip_ref
    sampler_id = str(next_id)
    next_id += 1
    graph[sampler_id] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "positive": ["2", 0],
            "negative": ["3", 0],
            "latent_image": ["4", 0],
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": sampler,
            "scheduler": scheduler,
            "denoise": denoise,
        },
    }
    decode_id = str(next_id)
    next_id += 1
    graph[decode_id] = {"class_type": "VAEDecode", "inputs": {"samples": [sampler_id, 0], "vae": ["1", 2]}}
    save_id = str(next_id)
    graph[save_id] = {
        "class_type": "SaveImage",
        "inputs": {"images": [decode_id, 0], "filename_prefix": filename_prefix},
    }
    return graph
