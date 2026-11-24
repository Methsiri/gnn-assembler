"""Build a 3MF package with OPC relationships to tasks and G-code."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from gnn_assembler.assembly import Assembly
from gnn_assembler.job.tasks_xml import PROCESS, AssemblyTask, smos_label

_MODEL_TYPE = "application/vnd.ms-package.3dmanufacturing-3dmodel+xml"
_GCODE_REL = "application/gcode"
_XML_REL = "application/xml"
_MODEL_REL = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
_SMOS = "https://am3lab.org/SMOS"
_IDENTITY = "1 0 0 0 1 0 0 0 1 0 0 0"


def write_3mf(path: str | Path, assembly: Assembly, tasks: list[AssemblyTask], tasks_xml: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(build_3mf(assembly, tasks, tasks_xml))


def build_3mf(assembly: Assembly, tasks: list[AssemblyTask], tasks_xml: str) -> bytes:
    """Construct the package entirely in memory with deflated entries."""

    entries: dict[str, str] = {
        "[Content_Types].xml": _content_types(),
        "_rels/.rels": _package_rels(),
        "3D/3dmodel.model": _model_xml(assembly, tasks),
        "3D/_rels/3dmodel.model.rels": _model_rels(tasks),
        "Attachments/Tasks.xml": tasks_xml,
    }
    for task in tasks:
        entries[task.gcode_path] = task.gcode_body
        entries[task.canonical_gcode_path] = task.gcode_body
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in entries.items():
            archive.writestr(name, payload)
    return buffer.getvalue()


def _content_types() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
        f'  <Default Extension="model" ContentType="{_MODEL_TYPE}"/>\n'
        '  <Default Extension="xml" ContentType="application/xml"/>\n'
        '  <Default Extension="gcode" ContentType="application/gcode"/>\n'
        "</Types>\n"
    )


def _package_rels() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        f'  <Relationship Target="/3D/3dmodel.model" Id="rel-model" Type="{_MODEL_REL}"/>\n'
        "</Relationships>\n"
    )


def _model_rels(tasks: list[AssemblyTask]) -> str:
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
        f'  <Relationship Target="/Attachments/Tasks.xml" Id="rel-tasks" Type="{_XML_REL}"/>',
    ]
    for task in tasks:
        lines.append(
            "  <Relationship"
            f' Target="/{task.canonical_gcode_path}" Id="rel-canonical-{task.task_id}" Type="{_GCODE_REL}"/>'
        )
        lines.append(
            f'  <Relationship Target="/{task.gcode_path}" Id="rel-gcode-{task.task_id}" Type="{_GCODE_REL}"/>'
        )
    lines.append("</Relationships>")
    return "\n".join(lines) + "\n"


def _meta(name: str, value: str, *, boolean: bool = False) -> str:
    kind = ' type="xs:boolean"' if boolean else ""
    text = escape(value, {'"': "&quot;"})
    return f'        <metadata name="customXMLNS0:{name}"{kind} preserve="1">{text}</metadata>'


def _state(part_id: str) -> str:
    return json.dumps(
        {
            "partId": part_id,
            "frameId": "",
            "frameCategory": "",
            "link": "",
            "pose": _IDENTITY,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
            "hasEuler": True,
        },
        separators=(",", ":"),
    )


def _task_metadata(task: AssemblyTask, object_id: int) -> list[str]:
    label = smos_label(task.task_id)
    prerequisites = ",".join(smos_label(item) for item in task.prerequisites)
    return [
        _meta("task_uuid", f"{task.task_uuid}|{label}"),
        _meta("taskid", label),
        _meta("description", task.part_name),
        _meta("process", PROCESS),
        _meta("bot", ""),
        _meta("bot_category", ""),
        _meta("floor_tile", ""),
        _meta("floor_tile_category", ""),
        _meta("buildplate", ""),
        _meta("buildplate_category", ""),
        _meta("prerequisite_tasks", prerequisites),
        _meta("is_initial_task", "true" if not task.prerequisites else "false", boolean=True),
        _meta("material", ""),
        _meta("material_category", ""),
        _meta("initial_state", _state("")),
        _meta("final_state", _state(task.part_name)),
        _meta("title", f"{label}_{task.part_name}"),
        _meta("objectid", str(object_id)),
        _meta("canvasX", ""),
        _meta("canvasY", ""),
        _meta("sequence", str(task.sequence)),
        _meta("canonical_gcode_filepath", f"/{task.canonical_gcode_path}"),
        _meta("gcode_filepath", f"/{task.gcode_path}"),
    ]


def _model_xml(assembly: Assembly, tasks: list[AssemblyTask]) -> str:
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<model unit="millimeter" xml:lang="en-US"',
        '  xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"',
        '  xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06"',
        f'  xmlns:customXMLNS0="{_SMOS}">',
        '  <metadata name="Application">gnn-assembler</metadata>',
        "  <resources>",
    ]
    object_ids = {index: object_id for object_id, index in enumerate(range(len(assembly.parts)), start=1)}
    shape_ids = {task.part_index: task.shape_id for task in tasks}
    for object_id, part in enumerate(assembly.parts, start=1):
        shape_id = shape_ids.get(object_id - 1, "")
        uuid_attr = f' p:UUID="{shape_id}"' if shape_id else ""
        lines.append(f'    <object id="{object_id}" type="model" name="{escape(part.name)}"{uuid_attr}>')
        lines.append("      <mesh>")
        lines.append("        <vertices>")
        for vertex in part.vertices:
            lines.append(f'          <vertex x="{vertex[0]:.6f}" y="{vertex[1]:.6f}" z="{vertex[2]:.6f}"/>')
        lines.append("        </vertices>")
        lines.append("        <triangles>")
        for tri in part.faces:
            lines.append(f'          <triangle v1="{int(tri[0])}" v2="{int(tri[1])}" v3="{int(tri[2])}"/>')
        lines.append("        </triangles>")
        lines.append("      </mesh>")
        lines.append("    </object>")
    lines.append("  </resources>")
    lines.append("  <build>")
    for task in tasks:
        lines.append(f'    <item objectid="{object_ids[task.part_index]}" transform="{_IDENTITY}">')
        lines.append("      <metadatagroup>")
        lines.extend(_task_metadata(task, object_ids[task.part_index]))
        lines.append("      </metadatagroup>")
        lines.append("    </item>")
    lines.append("  </build>")
    lines.append("</model>")
    return "\n".join(lines) + "\n"
