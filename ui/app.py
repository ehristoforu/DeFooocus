from __future__ import annotations

import json
from pathlib import Path
import time

from domain.presets import list_presets, load_preset
from domain.request import GenerationRequest, TaskMode
from domain.styles import load_styles, style_names
from engine.client import EngineClient
from engine.process import EngineProcess, build_launch_config
from engine.workflows.catalog import TemplateCatalog
from hardware import build_engine_args, detect_hardware, discover_hardware_settings, resolve_profile
from paths import AppPaths
from services.generation import GenerationService
from services.jobs import JobService, JobStatus


class AppRuntime:
    def __init__(self, paths: AppPaths):
        self.paths = paths
        self.catalog = TemplateCatalog.from_directory(paths.engine_dir / "blueprints")
        self.styles = load_styles(paths.styles)
        self.client: EngineClient | None = None
        self.process: EngineProcess | None = None

    def ensure_engine(self) -> EngineClient:
        if self.client is not None and self.process is not None and self.process.running:
            return self.client
        hardware = detect_hardware()
        settings = discover_hardware_settings(self.paths)
        profile = resolve_profile(settings.device, hardware)
        engine_args = build_engine_args(
            profile,
            hardware,
            reserve_vram_gb=settings.reserve_vram_gb,
            preview_method=settings.preview_method,
        )
        config = build_launch_config(
            self.paths,
            engine_args,
            log_file=self.paths.runtime / "engine.log",
        )
        process = EngineProcess(config)
        process.start()
        process.wait_ready(timeout=120.0)
        self.process = process
        self.client = process.client
        return self.client

    def stop_engine(self) -> None:
        if self.process is not None:
            self.process.stop()
        self.process = None
        self.client = None

    def generation_service(self) -> GenerationService:
        client = self.ensure_engine()
        return GenerationService(self.paths, JobService(client), self.catalog)


def build_ui(runtime: AppRuntime, *, preset_name: str = "default"):
    import gradio as gr

    preset = load_preset(runtime.paths.presets, preset_name)
    presets = list_presets(runtime.paths.presets)
    templates = [""] + runtime.catalog.names()
    styles = style_names(runtime.styles)
    default_width, default_height = preset.aspect_ratio

    def run_generation(
        prompt_value,
        negative_value,
        template_value,
        model_value,
        width,
        height,
        steps,
        cfg,
        seed,
        batch,
        styles_selected,
        params_json,
        input_image_path,
        input_mask_path,
        operation,
        denoise,
        progress=gr.Progress(),
    ):
        if not prompt_value.strip():
            yield "Введите промпт.", []
            return
        try:
            params = json.loads(params_json or "{}")
            if not isinstance(params, dict):
                raise ValueError("Параметры шаблона должны быть JSON-объектом")
        except (json.JSONDecodeError, ValueError) as exc:
            yield f"Ошибка параметров шаблона: {exc}", []
            return
        yield "Запуск движка...", []
        try:
            service = runtime.generation_service()
        except Exception as exc:
            yield f"Ошибка запуска движка: {exc}", []
            return
        mode = TaskMode.TXT2IMG
        init_path = None
        mask_path = None
        if operation == "Image to Image":
            if not input_image_path:
                yield "Загрузите входное изображение.", []
                return
            if template_value:
                yield "Режим Input Image пока работает без Workflow-шаблона.", []
                return
            mode = TaskMode.IMG2IMG
            init_path = Path(input_image_path)
        elif operation == "Inpaint":
            if not input_image_path or not input_mask_path:
                yield "Загрузите изображение и маску.", []
                return
            if template_value:
                yield "Режим Input Image пока работает без Workflow-шаблона.", []
                return
            mode = TaskMode.INPAINT
            init_path = Path(input_image_path)
            mask_path = Path(input_mask_path)
        request = GenerationRequest(
            prompt=prompt_value,
            negative_prompt=negative_value,
            styles=list(styles_selected or []),
            mode=mode,
            template=template_value or None,
            template_params=params,
            model=model_value,
            width=int(width),
            height=int(height),
            steps=int(steps),
            cfg=float(cfg),
            seed=int(seed),
            batch=int(batch),
            denoise=float(denoise),
            init_image=init_path,
            mask_image=mask_path,
        )
        resolved = service.resolve(request, runtime.client)
        job = service.jobs.submit(resolved.graph, extra_data={"defooocus": {"prompt": resolved.prompt}})
        client = runtime.client
        assert client is not None
        started = time.monotonic()
        while job.status in (JobStatus.PENDING, JobStatus.RUNNING):
            service.jobs.refresh(job)
            elapsed = time.monotonic() - started
            yield f"Генерация... {elapsed:.1f} с (seed {resolved.seed})", []
            if job.status in (JobStatus.PENDING, JobStatus.RUNNING):
                time.sleep(0.5)
        if job.status != JobStatus.SUCCEEDED:
            yield f"Ошибка: {job.error or job.status.value}", []
            return
        saved = service.save_outputs(job, resolved, client)
        yield f"Готово: {len(saved)} файл(ов), seed {resolved.seed}", [str(path) for path in saved]

    with gr.Blocks(title="DeFooocus Remastered") as demo:
        with gr.Row():
            with gr.Column(scale=2):
                with gr.Tab("Generation"):
                    gallery = gr.Gallery(label="Gallery", columns=2, height=600, object_fit="contain")
                    with gr.Row():
                        prompt = gr.Textbox(label="Prompt", lines=3, placeholder="Type prompt here...", scale=4)
                    with gr.Row():
                        negative = gr.Textbox(label="Negative Prompt", lines=1, scale=4)
                    with gr.Row():
                        generate_button = gr.Button("Generate", variant="primary", scale=3)
                        stop_button = gr.Button("Stop", scale=1)
                    status = gr.Markdown("")
                with gr.Tab("Input Image"):
                    input_image = gr.Image(label="Input Image", type="filepath")
                    input_mask = gr.Image(label="Mask (white = area)", type="filepath")
                    operation = gr.Radio(
                        label="Mode",
                        choices=["Off", "Image to Image", "Inpaint"],
                        value="Off",
                    )
                    denoise_slider = gr.Slider(
                        label="Denoise Strength",
                        minimum=0.0,
                        maximum=1.0,
                        step=0.01,
                        value=0.6,
                    )
                    gr.Markdown("Для Input Image выберите модель и размеры на вкладке Settings.")
                with gr.Tab("Metadata"):
                    metadata_image = gr.Image(label="Image", type="filepath")
                    metadata_view = gr.JSON(label="Metadata")

                    def read_meta(path):
                        from domain.metadata import read_image_metadata

                        if not path:
                            return {}
                        meta = read_image_metadata(path)
                        return {"prompt": meta.prompt, "negative_prompt": meta.negative_prompt, "params": meta.params}

                    metadata_image.change(read_meta, metadata_image, metadata_view)
            with gr.Column(scale=1):
                with gr.Tab("Settings"):
                    preset_dropdown = gr.Dropdown(label="Preset", choices=presets, value=preset_name if preset_name in presets else "default")
                    template_dropdown = gr.Dropdown(label="Workflow", choices=templates, value="")
                    model_box = gr.Textbox(label="Model", value=preset.model)
                    with gr.Row():
                        width_box = gr.Number(label="Width", value=default_width, precision=0)
                        height_box = gr.Number(label="Height", value=default_height, precision=0)
                    with gr.Row():
                        steps_box = gr.Number(label="Steps", value=preset.steps, precision=0)
                        cfg_box = gr.Number(label="CFG", value=float(preset.values.get("default_cfg_scale", 4.0)))
                    with gr.Row():
                        seed_box = gr.Number(label="Seed (-1 random)", value=-1, precision=0)
                        batch_box = gr.Number(label="Batch", value=1, precision=0, minimum=1)
                with gr.Tab("Styles"):
                    style_box = gr.CheckboxGroup(label="Styles", choices=styles, value=[name for name in preset.styles if name in styles])
                with gr.Tab("Advanced"):
                    params_box = gr.Textbox(label="Template parameters (JSON)", value="{}", lines=6)
                    gr.Markdown("Параметры выбранного workflow; неизвестные шаблоны доступны полностью.")
                with gr.Tab("System"):
                    doctor_button = gr.Button("Check system")
                    doctor_output = gr.Textbox(label="System", lines=8)

                    def doctor():
                        from hardware import hardware_report

                        hardware = detect_hardware()
                        return hardware_report(hardware, discover_hardware_settings(runtime.paths).device)

                    doctor_button.click(doctor, outputs=doctor_output)

        def on_preset(name):
            selected = load_preset(runtime.paths.presets, name or "default")
            width, height = selected.aspect_ratio
            return (
                selected.model,
                width,
                height,
                selected.steps,
                float(selected.values.get("default_cfg_scale", 4.0)),
                [style for style in selected.styles if style in styles],
            )

        preset_dropdown.change(
            on_preset,
            preset_dropdown,
            [model_box, width_box, height_box, steps_box, cfg_box, style_box],
        )
        generate_button.click(
            run_generation,
            [
                prompt, negative, template_dropdown, model_box, width_box, height_box, steps_box, cfg_box,
                seed_box, batch_box, style_box, params_box, input_image, input_mask, operation, denoise_slider,
            ],
            [status, gallery],
        )
        stop_button.click(lambda: runtime.client.interrupt() if runtime.client else None)
    return demo
