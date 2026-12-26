from pathlib import Path
import os


class AppPaths:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.runtime = self.root / "runtime"
        self.engine_dir = self.root / "vendor" / "ComfyUI"
        self.engine_runtime = self.runtime / "engine"
        self.models = self.root / "models"
        self.outputs = self.root / "outputs"
        self.presets = self.root / "presets"
        self.styles = self.root / "sdxl_styles"
        self.wildcards = self.root / "wildcards"
        self.language = self.root / "language"
        self.online = self.root / "online"
        self.assets = self.root / "assets"
        self.config_file = self.root / "config.txt"

    @classmethod
    def discover(cls) -> "AppPaths":
        root = os.environ.get("DEFOOOCUS_ROOT")
        if root:
            return cls(Path(root))
        return cls(Path(__file__).resolve().parent)

    def ensure_runtime(self) -> None:
        for path in (
            self.runtime,
            self.engine_runtime,
            self.engine_runtime / "input",
            self.engine_runtime / "output",
            self.engine_runtime / "temp",
            self.engine_runtime / "user",
            self.engine_runtime / "custom_nodes",
            self.outputs,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def model_folders(self) -> dict[str, Path]:
        return {
            "checkpoints": self.models / "checkpoints",
            "loras": self.models / "loras",
            "vae": self.models / "vae",
            "text_encoders": self.models / "clip",
            "diffusion_models": self.models / "unet",
            "clip_vision": self.models / "clip_vision",
            "embeddings": self.models / "embeddings",
            "controlnet": self.models / "controlnet",
            "upscale_models": self.models / "upscale_models",
            "style_models": self.models / "style_models",
            "hypernetworks": self.models / "hypernetworks",
            "inpaint": self.models / "inpaint",
            "background_removal": self.models / "rembg",
        }
