from pathlib import Path

from domain.request import GenerationRequest
from engine.workflows.catalog import TemplateCatalog
from paths import AppPaths
from services.generation import GenerationService
from services.jobs import Job


class FakeClient:
    def __init__(self):
        self.graphs = []

    def post_prompt(self, graph, **kwargs):
        self.graphs.append(graph)
        return "pid"

    def get_history(self, prompt_id=None):
        return {"pid": {"outputs": {}, "status": {"status_str": "success", "completed": True, "messages": []}}}

    def delete_queue_item(self, prompt_id):
        pass

    def interrupt(self):
        pass

    def view_image(self, filename, subfolder="", folder_type="output"):
        return b"PNG"


ROOT = Path(__file__).resolve().parents[2]


def test_resolve_generic_request(tmp_path):
    paths = AppPaths(tmp_path)
    paths.engine_dir = ROOT / "vendor" / "ComfyUI"
    service = GenerationService(paths, __import__("services.jobs", fromlist=["JobService"]).JobService(FakeClient()))
    request = GenerationRequest(
        prompt="a cat",
        negative_prompt="blurry",
        model="model.safetensors",
        width=512,
        height=512,
        seed=42,
        steps=10,
        styles=["Fooocus Enhance"],
    )
    resolved = service.resolve(request)
    assert resolved.seed == 42
    assert "a cat" in resolved.prompt
    ksampler = next(node for node in resolved.graph.values() if node["class_type"] == "KSampler")
    assert ksampler["inputs"]["seed"] == 42
    assert ksampler["inputs"]["steps"] == 10
    assert resolved.metadata.prompt == resolved.prompt


def test_resolve_template_request(tmp_path):
    paths = AppPaths(tmp_path)
    paths.engine_dir = ROOT / "vendor" / "ComfyUI"
    catalog = TemplateCatalog.from_directory(paths.engine_dir / "blueprints")
    from services.jobs import JobService

    service = GenerationService(paths, JobService(FakeClient()), catalog)
    request = GenerationRequest(
        prompt="a dog",
        template="Text to Image (Flux.1 Dev)",
        width=640,
        height=640,
        seed=7,
        steps=12,
    )
    resolved = service.resolve(request)
    ksampler = next(node for node in resolved.graph.values() if node["class_type"] == "KSampler")
    assert ksampler["inputs"]["seed"] == 7
    assert ksampler["inputs"]["steps"] == 12
    latent = next(node for node in resolved.graph.values() if node["class_type"] == "EmptySD3LatentImage")
    assert latent["inputs"]["width"] == 640


def test_generate_saves_png_with_metadata(tmp_path):
    paths = AppPaths(tmp_path)
    paths.engine_dir = ROOT / "vendor" / "ComfyUI"
    from services.jobs import JobService

    client = FakeClient()

    class PNGClient(FakeClient):
        def get_history(self, prompt_id=None):
            return {
                "pid": {
                    "outputs": {"9": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}},
                    "status": {"status_str": "success", "completed": True, "messages": [["execution_success", {}]]},
                }
            }

        def view_image(self, filename, subfolder="", folder_type="output"):
            from io import BytesIO
            from PIL import Image

            buffer = BytesIO()
            Image.new("RGB", (2, 2), "blue").save(buffer, format="PNG")
            return buffer.getvalue()

    client2 = PNGClient()
    service = GenerationService(paths, JobService(client2))
    job, resolved = service.generate(GenerationRequest(prompt="cat", model="m.safetensors", seed=1))
    saved = service.save_outputs(job, resolved, client2, tmp_path / "out")
    assert len(saved) == 1
    assert saved[0].exists()
    from domain.metadata import read_image_metadata

    meta = read_image_metadata(saved[0])
    assert "cat" in meta.prompt


def test_resolve_img2img_uploads_image(tmp_path):
    from domain.request import TaskMode
    from services.jobs import JobService

    class UploadClient(FakeClient):
        def __init__(self):
            super().__init__()
            self.uploads = []

        def upload_image(self, path, overwrite=True, image_type="input"):
            self.uploads.append(str(path))
            return {"name": "uploaded.png", "subfolder": "", "type": "input"}

    paths = AppPaths(tmp_path)
    paths.engine_dir = ROOT / "vendor" / "ComfyUI"
    client = UploadClient()
    service = GenerationService(paths, JobService(client))
    image = tmp_path / "in.png"
    image.write_bytes(b"x")
    request = GenerationRequest(prompt="cat", model="m.safetensors", mode=TaskMode.IMG2IMG, init_image=image)
    resolved = service.resolve(request, client)
    classes = {node["class_type"] for node in resolved.graph.values()}
    assert "LoadImage" in classes
    assert client.uploads == [str(image)]
    load = next(node for node in resolved.graph.values() if node["class_type"] == "LoadImage")
    assert load["inputs"]["image"] == "uploaded.png"


def test_save_outputs_formats_and_grid(tmp_path):
    from services.jobs import Job, JobService
    from services.generation import GenerationService
    from io import BytesIO
    from PIL import Image

    class MultiClient(FakeClient):
        def get_history(self, prompt_id=None):
            return {
                "pid": {
                    "outputs": {
                        "9": {"images": [{"filename": "a.png"}, {"filename": "b.png"}]}
                    },
                    "status": {"status_str": "success", "completed": True, "messages": [["execution_success", {}]]},
                }
            }

        def view_image(self, filename, subfolder="", folder_type="output"):
            buffer = BytesIO()
            Image.new("RGB", (4, 4), "red").save(buffer, format="PNG")
            return buffer.getvalue()

    paths = AppPaths(tmp_path)
    client = MultiClient()
    service = GenerationService(paths, JobService(client))
    job, resolved = service.generate(GenerationRequest(prompt="cat", model="m.safetensors", seed=1))
    saved = service.save_outputs(job, resolved, client, tmp_path / "out", output_format="jpg", make_grid=True)
    assert any(path.suffix == ".jpg" for path in saved)
    assert any(path.name.endswith("_grid.jpg") for path in saved)
    assert all(path.exists() for path in saved)
