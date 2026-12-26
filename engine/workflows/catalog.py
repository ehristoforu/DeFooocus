from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .blueprints import CompiledWorkflow, load_blueprints
from .semantics import classify_inputs


@dataclass
class TemplateInfo:
    workflow: CompiledWorkflow
    roles: dict[str, list[str]]
    media: str

    def input_defaults(self) -> dict:
        return {item.name: item.default for item in self.workflow.inputs}


def media_kind(workflow: CompiledWorkflow) -> str:
    types = " ".join(workflow.output_types).upper()
    if "VIDEO" in types:
        return "video"
    if "AUDIO" in types:
        return "audio"
    if "3D" in types or "MESH" in types or "FILE_3D" in types:
        return "3d"
    name = workflow.name.upper()
    if "AUDIO" in name or "MUSIC" in name:
        return "audio"
    if "VIDEO" in name:
        return "video"
    if "3D" in name or "MODEL" in name:
        return "3d"
    return "image"


class TemplateCatalog:
    def __init__(self, workflows: list[CompiledWorkflow]):
        self.templates: dict[str, TemplateInfo] = {}
        for workflow in workflows:
            info = TemplateInfo(
                workflow=workflow,
                roles=classify_inputs(workflow.inputs),
                media=media_kind(workflow),
            )
            self.templates[workflow.name] = info

    @classmethod
    def from_directory(cls, directory: Path) -> "TemplateCatalog":
        return cls(load_blueprints(directory))

    def names(self) -> list[str]:
        return sorted(self.templates)

    def get(self, name: str) -> TemplateInfo:
        return self.templates[name]

    def categories(self) -> dict[str, list[str]]:
        grouped: dict[str, list[str]] = {}
        for name, info in sorted(self.templates.items()):
            grouped.setdefault(info.workflow.category, []).append(name)
        return grouped

    def by_media(self, media: str) -> list[str]:
        return sorted(name for name, info in self.templates.items() if info.media == media)

    def search(self, query: str) -> list[str]:
        needle = query.strip().lower()
        if not needle:
            return self.names()
        return sorted(name for name in self.templates if needle in name.lower())
