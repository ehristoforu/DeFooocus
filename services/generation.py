from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import random
import time
from typing import Callable

from domain.metadata import ImageMetadata, attach_png_metadata
from domain.presets import Preset, load_preset
from domain.request import GenerationRequest, TaskMode
from domain.styles import apply_styles, expand_wildcards, load_styles, load_wildcards
from engine.workflows.catalog import TemplateCatalog
from engine.workflows.generic import build_checkpoint_graph
from paths import AppPaths
from services.jobs import Job, JobService, JobStatus


@dataclass
class ResolvedGeneration:
    graph: dict[str, dict]
    seed: int
    prompt: str
    negative_prompt: str
    params: dict = field(default_factory=dict)
    metadata: ImageMetadata | None = None


class GenerationService:
    def __init__(self, paths: AppPaths, jobs: JobService, catalog: TemplateCatalog | None = None, preset: Preset | None = None):
        self.paths = paths
        self.jobs = jobs
        self.catalog = catalog
        self.preset = preset or load_preset(paths.presets, "default")
        self.styles = load_styles(paths.styles)
        self.wildcards = load_wildcards(paths.wildcards)

    def _template_catalog(self) -> TemplateCatalog:
        if self.catalog is None:
            self.catalog = TemplateCatalog.from_directory(self.paths.engine_dir / "blueprints")
        return self.catalog

    def resolve(self, request: GenerationRequest, client=None) -> ResolvedGeneration:
        seed = request.seed if request.seed >= 0 else random.randint(0, 2**32 - 1)
        prompt, style_negative = apply_styles(request.prompt, request.styles, self.styles)
        prompt = expand_wildcards(prompt, self.wildcards, random.Random(seed))
        negative = request.negative_prompt or style_negative
        if request.template:
            info = self._template_catalog().get(request.template)
            values = info.input_defaults()
            values.update(request.template_params)
            for role in info.roles.get("prompt", []):
                values[role] = prompt
            for role in info.roles.get("negative_prompt", []):
                if negative:
                    values[role] = negative
            exposed = {
                "width": request.width,
                "height": request.height,
                "seed": seed,
                "steps": request.steps,
                "cfg": request.cfg,
                "denoise": request.denoise,
                "sampler": request.sampler,
                "scheduler": request.scheduler,
                "batch": request.batch,
            }
            for role, value in exposed.items():
                for name in info.roles.get(role, []):
                    values[name] = value
            if request.model:
                for role in info.roles.get("model", []):
                    if values.get(role):
                        values[role] = request.model
            graph = info.workflow.bind(values)
            _apply_template_overrides(graph, request, seed)
            params = {"template": request.template, "prompt": prompt, "negative_prompt": negative, "seed": seed, **values}
        else:
            init_name = request.extra.get("init_image_name")
            mask_name = request.extra.get("mask_name")
            if request.mode in (TaskMode.IMG2IMG, TaskMode.INPAINT):
                if request.init_image is None and not init_name:
                    raise ValueError("Input image is required for img2img/inpaint")
                if not init_name:
                    if client is None:
                        raise ValueError("Engine client is required to upload input image")
                    init_name = client.upload_image(request.init_image, image_type="input")["name"]
                if request.mode == TaskMode.INPAINT:
                    if request.mask_image is None and not mask_name:
                        raise ValueError("Mask image is required for inpaint")
                    if not mask_name:
                        mask_name = client.upload_image(request.mask_image, image_type="input")["name"]
            graph = build_checkpoint_graph(
                request.model or self.preset.model,
                prompt,
                negative,
                width=request.width,
                height=request.height,
                steps=request.steps,
                cfg=request.cfg,
                sampler=request.sampler,
                scheduler=request.scheduler,
                seed=seed,
                batch=request.batch,
                denoise=request.denoise,
                loras=request.loras,
                init_image=init_name,
                mask_image=mask_name,
            )
            params = {
                "prompt": prompt,
                "negative_prompt": negative,
                "seed": seed,
                "width": request.width,
                "height": request.height,
                "steps": request.steps,
                "cfg": request.cfg,
                "sampler": request.sampler,
                "scheduler": request.scheduler,
                "model": request.model or self.preset.model,
            }
        metadata = ImageMetadata(
            prompt=prompt,
            negative_prompt=negative,
            styles=list(request.styles),
            params=params,
            workflow=graph,
        )
        return ResolvedGeneration(
            graph=graph,
            seed=seed,
            prompt=prompt,
            negative_prompt=negative,
            params=params,
            metadata=metadata,
        )

    def generate(self, request: GenerationRequest, on_update: Callable[[Job], None] | None = None, timeout: float = 3600.0) -> tuple[Job, ResolvedGeneration]:
        resolved = self.resolve(request, self.jobs.client)
        job = self.jobs.submit(resolved.graph, extra_data={"defooocus": {"prompt": resolved.prompt, "seed": resolved.seed}})
        self.jobs.run(job, timeout=timeout, on_update=on_update)
        return job, resolved

    def save_outputs(
        self,
        job: Job,
        resolved: ResolvedGeneration,
        client,
        output_root: Path | None = None,
        output_format: str = "png",
        make_grid: bool = False,
    ) -> list[Path]:
        if job.status != JobStatus.SUCCEEDED:
            raise RuntimeError(f"Job did not succeed: {job.status.value} {job.error or ''}")
        output_format = output_format.lower().lstrip(".")
        if output_format not in ("png", "jpg", "jpeg", "webp"):
            output_format = "png"
        root = output_root or (self.paths.outputs / time.strftime("%Y-%m-%d"))
        root.mkdir(parents=True, exist_ok=True)
        stem = time.strftime("%H%M%S") + f"_{resolved.seed}"
        saved: list[Path] = []
        image_bytes_list: list[bytes] = []
        index = 0
        for node_output in job.outputs.values():
            for media_type in ("images", "gifs", "videos", "audio"):
                for item in node_output.get(media_type, []) or []:
                    filename = item.get("filename")
                    if not filename:
                        continue
                    data = client.view_image(filename, item.get("subfolder", ""), item.get("type", "output"))
                    suffix = Path(filename).suffix or ".png"
                    if media_type == "images":
                        data = _convert_image(data, output_format)
                        suffix = ".jpg" if output_format == "jpeg" else f".{output_format}"
                        image_bytes_list.append(data)
                        if suffix == ".png" and resolved.metadata is not None:
                            data = attach_png_metadata(data, resolved.metadata)
                    target = root / f"{stem}_{index}{suffix}"
                    target.write_bytes(data)
                    index += 1
                    saved.append(target)
        if make_grid and len(image_bytes_list) > 1:
            grid_bytes = _make_grid(image_bytes_list, output_format)
            grid_path = root / f"{stem}_grid{'.jpg' if output_format == 'jpeg' else '.' + output_format}"
            grid_path.write_bytes(grid_bytes)
            saved.append(grid_path)
        if resolved.metadata is not None:
            (root / f"{stem}.json").write_text(
                json.dumps(resolved.params, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return saved


def _convert_image(data: bytes, output_format: str) -> bytes:
    from io import BytesIO
    from PIL import Image

    if output_format == "png":
        return data
    image = Image.open(BytesIO(data))
    if output_format in ("jpg", "jpeg") and image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    output = BytesIO()
    image.save(output, format="JPEG" if output_format in ("jpg", "jpeg") else "WEBP", quality=95)
    return output.getvalue()


def _make_grid(images: list[bytes], output_format: str) -> bytes:
    from io import BytesIO
    from PIL import Image

    opened = [Image.open(BytesIO(data)).convert("RGB") for data in images]
    width = sum(image.width for image in opened)
    height = max(image.height for image in opened)
    grid = Image.new("RGB", (width, height), "black")
    offset = 0
    for image in opened:
        grid.paste(image, (offset, 0))
        offset += image.width
    output = BytesIO()
    if output_format == "png":
        grid.save(output, format="PNG")
    elif output_format in ("jpg", "jpeg"):
        grid.save(output, format="JPEG", quality=95)
    else:
        grid.save(output, format="WEBP", quality=95)
    return output.getvalue()


def _apply_template_overrides(graph: dict[str, dict], request: GenerationRequest, seed: int) -> None:
    for node in graph.values():
        inputs = node.get("inputs", {})
        for key in list(inputs):
            if key.lower() in ("seed", "noise_seed"):
                inputs[key] = seed
        if request.steps != 25 and "steps" in inputs:
            inputs["steps"] = request.steps
        if request.cfg != 4.0:
            for key in ("cfg", "guidance", "guidance_scale"):
                if key in inputs:
                    inputs[key] = request.cfg
        if request.sampler != "dpmpp_2m_sde" and "sampler_name" in inputs:
            inputs["sampler_name"] = request.sampler
        if request.scheduler != "karras" and "scheduler" in inputs:
            inputs["scheduler"] = request.scheduler
        if request.denoise != 1.0 and "denoise" in inputs:
            inputs["denoise"] = request.denoise
        if request.batch != 1 and "batch_size" in inputs:
            inputs["batch_size"] = request.batch
        if request.width != 1024 and "width" in inputs:
            inputs["width"] = request.width
        if request.height != 1024 and "height" in inputs:
            inputs["height"] = request.height
