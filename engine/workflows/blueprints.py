from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

CONTROL_VALUES = {"fixed", "increment", "decrement", "randomize"}
UI_ONLY_TYPES = {
    "Note",
    "MarkdownNote",
    "Reroute",
    "PrimitiveNode",
    "GetNode",
    "SetNode",
    "ConvertAgent",
}
PRIMITIVE_TYPES = {
    "PrimitiveInt",
    "PrimitiveFloat",
    "PrimitiveString",
    "PrimitiveStringMultiline",
    "PrimitiveBoolean",
}


@dataclass(frozen=True)
class TemplateInput:
    name: str
    label: str
    type: str
    default: Any = None
    link_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class TemplateRef:
    name: str


@dataclass
class CompiledWorkflow:
    name: str
    category: str
    source: str
    inputs: list[TemplateInput]
    graph: dict[str, dict[str, Any]]
    output_types: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def bind(self, values: dict[str, Any]) -> dict[str, dict[str, Any]]:
        def resolve(value: Any) -> Any:
            if isinstance(value, TemplateRef):
                if value.name not in values and value.name not in {i.name for i in self.inputs}:
                    raise ValueError(f"Unknown template input: {value.name}")
                return values.get(value.name, _input_default(self, value.name))
            if isinstance(value, list):
                return [resolve(item) for item in value]
            if isinstance(value, dict):
                return {key: resolve(item) for key, item in value.items()}
            return value

        return {
            node_id: {key: resolve(value) for key, value in inputs.items()}
            for node_id, inputs in self.graph.items()
        }


def _input_default(workflow: CompiledWorkflow, name: str) -> Any:
    for template_input in workflow.inputs:
        if template_input.name == name:
            return template_input.default
    raise ValueError(f"Unknown template input: {name}")


class BlueprintCompiler:
    def __init__(self, definitions: dict[str, dict], object_info: dict | None = None):
        self.subgraphs = {item["id"]: item for item in definitions.get("subgraphs", [])}
        self.object_info = object_info or {}

    def compile(self, data: dict, name: str, source: str) -> CompiledWorkflow:
        definitions = data.get("definitions") or {}
        self.subgraphs = {item["id"]: item for item in definitions.get("subgraphs", [])}
        top_nodes = data.get("nodes") or []
        subgraph_node = next((node for node in top_nodes if node.get("type") in self.subgraphs), None)
        if subgraph_node is None:
            raise ValueError(f"Blueprint {name} has no executable subgraph")
        subgraph = self.subgraphs[subgraph_node["type"]]
        inputs = self._template_inputs(subgraph)

        link_values: dict[int, Any] = {}
        for template_input in inputs:
            for link_id in template_input.link_ids:
                link_values[link_id] = TemplateRef(template_input.name)

        graph: dict[str, dict[str, Any]] = {}
        self._compile_subgraph(
            subgraph,
            prefix="",
            external_values=link_values,
            graph=graph,
            forced_defaults={},
        )
        graph = _strip_disabled_nodes(graph, self.object_info)
        output_types = tuple(
            output.get("type", "")
            for output in (subgraph.get("outputs") or [])
            if output.get("type")
        )
        return CompiledWorkflow(
            name=subgraph.get("name") or name,
            category=name.split(" (", 1)[0],
            source=source,
            inputs=inputs,
            graph=graph,
            output_types=output_types,
            metadata={"source_node_count": len(top_nodes)},
        )

    def _template_inputs(self, subgraph: dict) -> list[TemplateInput]:
        links = _link_map(subgraph.get("links") or [])
        nodes = {node["id"]: node for node in subgraph.get("nodes", [])}
        widget_values = {
            node["id"]: _widget_map(node)
            for node in subgraph.get("nodes", [])
            if node.get("type") not in UI_ONLY_TYPES
        }
        inputs = []
        for input_def in subgraph.get("inputs") or []:
            link_ids = tuple(input_def.get("linkIds") or ())
            default = None
            target_link_id = None
            for link_id in link_ids:
                link = links.get(link_id)
                if link is None:
                    continue
                target_link_id = link.get("target_id")
                target_node = nodes.get(link.get("target_id"), {})
                target_slot = link.get("target_slot", 0)
                target_input_name = _input_name_at(target_node, target_slot)
                if target_input_name:
                    default = widget_values.get(target_link_id, {}).get(target_input_name)
                    if default is not None:
                        break
            inputs.append(
                TemplateInput(
                    name=str(input_def.get("name", "")),
                    label=str(input_def.get("label") or input_def.get("name") or ""),
                    type=str(input_def.get("type", "")),
                    default=default,
                    link_ids=link_ids,
                )
            )
        return inputs

    def _compile_subgraph(
        self,
        subgraph: dict,
        *,
        prefix: str,
        external_values: dict[int, Any],
        graph: dict[str, dict[str, Any]],
        forced_defaults: dict[str, Any],
    ) -> tuple[dict[int, Any], list[Any]]:
        links = _link_map(subgraph.get("links") or [])
        nodes = {node["id"]: node for node in subgraph.get("nodes", [])}
        widget_maps = {
            node["id"]: _widget_map(node)
            for node in subgraph.get("nodes", [])
            if node.get("type") not in UI_ONLY_TYPES
        }
        resolved_links: dict[int, Any] = {}
        resolving: set[int] = set()
        instance_outputs: dict[int, list[Any]] = {}
        instance_inputs: dict[int, dict[int, Any]] = {}

        def node_input_value(node: dict, input_index: int) -> Any:
            node_inputs = node.get("inputs") or []
            if input_index >= len(node_inputs):
                return None
            input_def = node_inputs[input_index]
            if input_def.get("link") is not None:
                return resolve_link(input_def["link"])
            widget_name = (input_def.get("widget") or {}).get("name") or input_def.get("name")
            return widget_maps.get(node["id"], {}).get(widget_name)

        def resolve_link(link_id: int) -> Any:
            if link_id in external_values:
                return external_values[link_id]
            if link_id in resolved_links:
                return resolved_links[link_id]
            if link_id in resolving:
                return None
            resolving.add(link_id)
            link = links.get(link_id)
            if link is None:
                resolving.discard(link_id)
                return None
            origin_node = nodes.get(link.get("origin_id"))
            if origin_node is None:
                resolving.discard(link_id)
                return None
            origin_type = origin_node.get("type")
            if origin_type == "Reroute":
                reroute_inputs = origin_node.get("inputs") or []
                value = resolve_link(reroute_inputs[0]["link"]) if reroute_inputs and reroute_inputs[0].get("link") is not None else None
            elif origin_type == "PrimitiveNode":
                values = origin_node.get("widgets_values") or []
                value = values[0] if values else None
            elif origin_type in PRIMITIVE_TYPES:
                value = _primitive_output(origin_node)
            elif origin_type in self.subgraphs:
                nested = instance_outputs.get(origin_node["id"])
                if nested is None:
                    nested = self._compile_instance(
                        origin_node,
                        prefix=prefix,
                        external_values=external_values,
                        graph=graph,
                        resolve_link=resolve_link,
                        links=links,
                        instance_outputs=instance_outputs,
                    )
                slot = int(link.get("origin_slot", 0))
                value = nested[slot] if slot < len(nested) else None
            else:
                node_id = self._node_id(prefix, origin_node["id"])
                value = [node_id, int(link.get("origin_slot", 0))]
            resolved_links[link_id] = value
            resolving.discard(link_id)
            return value

        for node in subgraph.get("nodes", []):
            node_type = node.get("type")
            if node_type in UI_ONLY_TYPES or node_type in PRIMITIVE_TYPES:
                continue
            if node.get("mode") == 2:
                continue
            if node_type in self.subgraphs:
                self._compile_instance(
                    node,
                    prefix=prefix,
                    external_values=external_values,
                    graph=graph,
                    resolve_link=resolve_link,
                    links=links,
                    instance_outputs=instance_outputs,
                )
                continue
            node_id = self._node_id(prefix, node["id"])
            inputs: dict[str, Any] = {}
            widget_map = widget_maps.get(node["id"], {})
            for input_def in node.get("inputs") or []:
                input_name = input_def.get("name")
                if not input_name:
                    continue
                link_id = input_def.get("link")
                if link_id is not None:
                    value = resolve_link(link_id)
                    if value is not None:
                        inputs[input_name] = value
                elif input_def.get("widget") is not None or input_name in widget_map:
                    value = widget_map.get((input_def.get("widget") or {}).get("name") or input_name)
                    if value is not None:
                        inputs[input_name] = value
            for name, value in widget_map.items():
                if name not in inputs and not any(
                    (inp.get("name") == name and inp.get("link") is not None)
                    for inp in (node.get("inputs") or [])
                ):
                    inputs[name] = value
            if node.get("mode") == 4:
                continue
            graph[node_id] = {"class_type": node_type, "inputs": inputs}

        return resolved_links, []

    def _compile_instance(
        self,
        node: dict,
        *,
        prefix: str,
        external_values: dict[int, Any],
        graph: dict[str, dict[str, Any]],
        resolve_link,
        links: dict[int, dict],
        instance_outputs: dict[int, list[Any]],
    ) -> list[Any]:
        subgraph = self.subgraphs[node["type"]]
        instance_prefix = f"{prefix}{node['id']}."
        nested_links = _link_map(subgraph.get("links") or [])
        nested_external = dict(external_values)
        omitted = _omitted_outputs(subgraph)
        node_inputs = node.get("inputs") or []
        for index, input_def in enumerate(node_inputs):
            link_id = input_def.get("link")
            value = resolve_link(link_id) if link_id is not None else None
            subgraph_input = _subgraph_input_by_slot(subgraph, index, input_def)
            if subgraph_input is None:
                continue
            for nested_link_id in subgraph_input.get("linkIds") or []:
                if value is not None:
                    nested_external[nested_link_id] = value
        tmp_graph: dict[str, dict[str, Any]] = {}
        self._compile_subgraph(
            subgraph,
            prefix=instance_prefix,
            external_values=nested_external,
            graph=tmp_graph,
            forced_defaults={},
        )
        graph.update(tmp_graph)
        outputs: list[Any] = []
        subgraph_nodes = {item["id"]: item for item in subgraph.get("nodes", [])}
        output_defs = subgraph.get("outputs") or []
        for output_def in output_defs:
            link_ids = output_def.get("linkIds") or []
            value = None
            if link_ids:
                link = nested_links.get(link_ids[0])
            else:
                link = None
            if link is None:
                outputs.append(None)
                continue
            origin_node = subgraph_nodes.get(link.get("origin_id"))
            if origin_node is None:
                outputs.append(None)
                continue
            if origin_node.get("type") in self.subgraphs:
                nested_value = instance_outputs.get(origin_node["id"])
                if nested_value is not None:
                    slot = int(link.get("origin_slot", 0))
                    outputs.append(nested_value[slot] if slot < len(nested_value) else None)
                else:
                    outputs.append(None)
                continue
            outputs.append([self._node_id(instance_prefix, origin_node["id"]), int(link.get("origin_slot", 0))])
        instance_outputs[node["id"]] = outputs
        return outputs

    @staticmethod
    def _node_id(prefix: str, node_id: Any) -> str:
        return f"{prefix}{node_id}"


def _link_map(raw_links: list) -> dict[int, dict]:
    links: dict[int, dict] = {}
    for link in raw_links:
        if isinstance(link, dict):
            links[int(link["id"])] = link
        elif isinstance(link, (list, tuple)) and len(link) >= 5:
            links[int(link[0])] = {
                "id": int(link[0]),
                "origin_id": link[1],
                "origin_slot": link[2],
                "target_id": link[3],
                "target_slot": link[4],
            }
    return links


def _widget_map(node: dict) -> dict[str, Any]:
    values = node.get("widgets_values")
    if not isinstance(values, list):
        return {}
    widget_inputs = [
        inp for inp in (node.get("inputs") or []) if inp.get("widget") is not None
    ]
    widget_map: dict[str, Any] = {}
    index = 0
    for input_def in widget_inputs:
        name = (input_def.get("widget") or {}).get("name") or input_def.get("name")
        if index >= len(values):
            break
        value = values[index]
        index += 1
        if isinstance(value, (int, float)) and not isinstance(value, bool) and index < len(values):
            if isinstance(values[index], str) and values[index] in CONTROL_VALUES:
                index += 1
        if name:
            widget_map[name] = value
    names = [name for name in widget_map]
    for input_def in widget_inputs:
        pass
    if not widget_inputs and values:
        widget_map["value"] = values[0]
    return widget_map


def _primitive_output(node: dict) -> Any:
    values = node.get("widgets_values") or []
    node_type = node.get("type")
    if node_type == "PrimitiveBoolean":
        return bool(values[0]) if values else False
    if node_type == "PrimitiveInt":
        return int(values[0]) if values else 0
    if node_type == "PrimitiveFloat":
        return float(values[0]) if values else 0.0
    return values[0] if values else ""


def _input_name_at(node: dict, slot: int) -> str | None:
    inputs = node.get("inputs") or []
    if 0 <= slot < len(inputs):
        input_def = inputs[slot]
        return (input_def.get("widget") or {}).get("name") or input_def.get("name")
    return None


def _subgraph_input_by_slot(subgraph: dict, index: int, input_def: dict) -> dict | None:
    inputs = subgraph.get("inputs") or []
    if index < len(inputs):
        return inputs[index]
    name = input_def.get("name")
    for item in inputs:
        if item.get("name") == name:
            return item
    return None


def _omitted_outputs(subgraph: dict) -> set[int]:
    return set()


def _strip_disabled_nodes(
    graph: dict[str, dict[str, Any]], object_info: dict
) -> dict[str, dict[str, Any]]:
    return graph


def load_blueprint(path: Path) -> CompiledWorkflow:
    data = json.loads(path.read_text(encoding="utf-8"))
    name = path.stem
    return BlueprintCompiler(data.get("definitions") or {}).compile(data, name, str(path))


def load_blueprints(directory: Path) -> list[CompiledWorkflow]:
    workflows = []
    for path in sorted(directory.glob("*.json")):
        try:
            workflows.append(load_blueprint(path))
        except Exception as exc:
            raise ValueError(f"Failed to compile blueprint {path.name}: {exc}") from exc
    return workflows
