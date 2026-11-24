"""Serialize the forward assembly order as an SMOS task list."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from xml.sax.saxutils import escape

import numpy as np

from gnn_assembler.assembly import Assembly
from gnn_assembler.geometry.collision import part_com
from gnn_assembler.geometry.graph import ContactGraph
from gnn_assembler.planning.search import RemovalStep, reverse_sequence

_IDENTITY = "1 0 0 0 1 0 0 0 1 0 0 0"
PROCESS = "Finger2PickPlacingTask"


def smos_label(task_id: int) -> str:
    return f"T{task_id}"


@dataclass
class AssemblyTask:
    task_id: int
    part_name: str
    part_index: int
    position: np.ndarray
    rotation_axis: np.ndarray
    rotation_angle: float
    insertion_direction: np.ndarray
    insertion_distance: float
    gcode_path: str
    gcode_body: str
    prerequisites: list[int]
    sequence: int
    task_uuid: str
    shape_id: str
    canonical_gcode_path: str


def build_tasks(
    assembly: Assembly,
    graph: ContactGraph,
    disassembly: list[RemovalStep],
    programs: list[tuple[str, str]],
) -> list[AssemblyTask]:
    """``programs`` follows disassembly order and holds ``(zip path, gcode text)``."""

    if len(programs) != len(disassembly):
        raise ValueError("Each disassembly step needs one G-code program")
    by_part = {step.part_index: (step, programs[index]) for index, step in enumerate(disassembly)}
    tasks: list[AssemblyTask] = []
    placed: list[tuple[int, int]] = []
    for step in reverse_sequence(disassembly):
        motion = by_part[step.part_index][0].motion
        _path, gcode_body = by_part[step.part_index][1]
        task_id = len(tasks) + 1
        prerequisites = [
            previous_id
            for previous_id, previous_index in placed
            if graph.pair(step.part_index, previous_index) is not None
        ]
        task_uuid = str(uuid.uuid4())
        filename = f"{task_uuid}_{smos_label(task_id)}.gcode"
        tasks.append(
            AssemblyTask(
                task_id=task_id,
                part_name=assembly.parts[step.part_index].name,
                part_index=step.part_index,
                position=part_com(assembly.parts[step.part_index]),
                rotation_axis=motion.axis_dir.copy(),
                rotation_angle=-motion.angle,
                insertion_direction=-motion.direction,
                insertion_distance=motion.distance,
                gcode_path=f"Attachments/gcode/{filename}",
                gcode_body=gcode_body,
                prerequisites=prerequisites,
                sequence=0,
                task_uuid=task_uuid,
                shape_id=str(uuid.uuid4()),
                canonical_gcode_path=f"Attachments/canonical-gcode/{filename}",
            )
        )
        placed.append((task_id, step.part_index))
    by_id = {task.task_id: task for task in tasks}
    for task in tasks:
        if task.prerequisites:
            task.sequence = 1 + max(by_id[prerequisite].sequence for prerequisite in task.prerequisites)
    return tasks


def _state(part_id: str) -> str:
    payload = {
        "partId": part_id,
        "frameId": "",
        "frameCategory": "",
        "link": "",
        "pose": _IDENTITY,
        "roll": 0.0,
        "pitch": 0.0,
        "yaw": 0.0,
        "hasEuler": True,
    }
    return json.dumps(payload, separators=(",", ":"))


def _xml(value: str) -> str:
    return escape(value, {'"': "&quot;"})


def tasks_to_xml(tasks: list[AssemblyTask]) -> str:
    """SMOS task attachment: one ``<task>`` per part, with sequence and prerequisites."""

    by_id = {task.task_id: task for task in tasks}
    lines: list[str] = []
    for task in tasks:
        label = smos_label(task.task_id)
        lines.append(f'<task UUID="{task.task_uuid}|{label}">')
        lines.append(f'  <metadata name="TaskID">{label}</metadata>')
        lines.append('  <metadata name="AssignedObjects">')
        lines.append(f'    <Object id="{task.shape_id}" ismasterselected="false">')
        lines.append(f"        <transform>{_IDENTITY}</transform>")
        lines.append("    </Object>")
        lines.append("  </metadata>")
        lines.append('  <metadata name="PrerequisiteTasks">')
        for prerequisite in task.prerequisites:
            earlier = by_id[prerequisite]
            lines.append(f'    <Task uuid="{earlier.task_uuid}|{smos_label(earlier.task_id)}" />')
        lines.append("  </metadata>")
        lines.append('  <metadata name="AssignedBot"></metadata>')
        lines.append('  <metadata name="AssignedBotCategory"></metadata>')
        lines.append('  <metadata name="AssignedFloorTile"></metadata>')
        lines.append('  <metadata name="AssignedFloorTileCategory"></metadata>')
        lines.append('  <metadata name="Material"></metadata>')
        lines.append('  <metadata name="MaterialCategory"></metadata>')
        lines.append('  <metadata name="AssignedBuildPlate"></metadata>')
        lines.append('  <metadata name="AssignedBuildPlateCategory"></metadata>')
        lines.append(f'  <metadata name="InitialState">{_xml(_state(""))}</metadata>')
        lines.append(f'  <metadata name="FinalState">{_xml(_state(task.part_name))}</metadata>')
        lines.append(f'  <metadata name="SequenceNumber">{task.sequence}</metadata>')
        lines.append("</task>")
    return "\n".join(lines) + "\n"
