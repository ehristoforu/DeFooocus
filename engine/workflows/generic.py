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
    init_image: str | None = None,
    mask_image: str | None = None,
) -> dict[str, dict]:
    graph: dict[str, dict] = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt, "clip": ["1", 1]}},
    }
    next_id = 4
    if init_image is None:
        graph["4"] = {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": width, "height": height, "batch_size": batch},
        }
        latent_ref = ["4", 0]
        next_id = 5
    else:
        load_id = str(next_id)
        scale_id = str(next_id + 1)
        graph[load_id] = {"class_type": "LoadImage", "inputs": {"image": init_image}}
        graph[scale_id] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": [load_id, 0],
                "upscale_method": "lanczos",
                "width": width,
                "height": height,
                "crop": "center",
            },
        }
        next_id += 2
        if mask_image is None:
            encode_id = str(next_id)
            graph[encode_id] = {
                "class_type": "VAEEncode",
                "inputs": {"pixels": [scale_id, 0], "vae": ["1", 2]},
            }
            latent_ref = [encode_id, 0]
            next_id += 1
        else:
            mask_load_id = str(next_id)
            mask_to_image_id = str(next_id + 1)
            mask_scale_id = str(next_id + 2)
            image_to_mask_id = str(next_id + 3)
            encode_id = str(next_id + 4)
            graph[mask_load_id] = {
                "class_type": "LoadImageMask",
                "inputs": {"image": mask_image, "channel": "red"},
            }
            graph[mask_to_image_id] = {
                "class_type": "MaskToImage",
                "inputs": {"mask": [mask_load_id, 0]},
            }
            graph[mask_scale_id] = {
                "class_type": "ImageScale",
                "inputs": {
                    "image": [mask_to_image_id, 0],
                    "upscale_method": "bilinear",
                    "width": width,
                    "height": height,
                    "crop": "center",
                },
            }
            graph[image_to_mask_id] = {
                "class_type": "ImageToMask",
                "inputs": {"image": [mask_scale_id, 0], "channel": "red"},
            }
            graph[encode_id] = {
                "class_type": "VAEEncodeForInpaint",
                "inputs": {
                    "pixels": [scale_id, 0],
                    "vae": ["1", 2],
                    "mask": [image_to_mask_id, 0],
                    "grow_mask_by": 6,
                },
            }
            latent_ref = [encode_id, 0]
            next_id += 5
    model_ref: list = ["1", 0]
    clip_ref: list = ["1", 1]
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
            "latent_image": latent_ref,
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
