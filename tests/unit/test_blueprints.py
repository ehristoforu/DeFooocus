from pathlib import Path

from engine.workflows.blueprints import TemplateRef, load_blueprint, load_blueprints


BLUEPRINTS = Path(__file__).resolve().parents[2] / "vendor" / "ComfyUI" / "blueprints"


def test_load_all_blueprints():
    workflows = load_blueprints(BLUEPRINTS)
    assert len(workflows) >= 100
    for workflow in workflows:
        assert workflow.graph, workflow.name
        assert workflow.inputs is not None
        for node in workflow.graph.values():
            assert node["class_type"] not in {
                "Note",
                "MarkdownNote",
                "Reroute",
                "PrimitiveNode",
            }, (workflow.name, node["class_type"])
            for value in node["inputs"].values():
                if isinstance(value, list):
                    assert len(value) == 2, (workflow.name, value)
                    assert isinstance(value[0], str), (workflow.name, value)
                    assert isinstance(value[1], int), (workflow.name, value)


def test_flux_blueprint_inputs_and_binding():
    workflow = load_blueprint(BLUEPRINTS / "Text to Image (Flux.1 Dev).json")
    names = {item.name for item in workflow.inputs}
    assert {"text", "width", "height", "seed", "unet_name", "clip_name1", "clip_name2", "vae_name"} <= names
    by_name = {item.name: item for item in workflow.inputs}
    assert by_name["width"].default == 1024
    bound = workflow.bind({"text": "a cat", "width": 512, "seed": 42})
    ksampler = [node for node in bound.values() if node["class_type"] == "KSampler"][0]
    assert ksampler["inputs"]["seed"] == 42
    assert ksampler["inputs"]["steps"] == 20
    latent = [node for node in bound.values() if node["class_type"] == "EmptySD3LatentImage"][0]
    assert latent["inputs"]["width"] == 512
    assert latent["inputs"]["height"] == 1024
    clip = [node for node in bound.values() if node["class_type"] == "CLIPTextEncode"][0]
    assert clip["inputs"]["text"] == "a cat"


def test_no_unresolved_template_refs_after_bind():
    workflows = load_blueprints(BLUEPRINTS)
    for workflow in workflows:
        values = {item.name: item.default for item in workflow.inputs}
        bound = workflow.bind(values)
        for node in bound.values():
            for value in node["inputs"].values():
                assert not isinstance(value, TemplateRef), (workflow.name, value)
