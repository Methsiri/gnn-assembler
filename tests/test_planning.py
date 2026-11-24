"""Physics search, reversal, and assembly metrics."""

from pathlib import Path

import numpy as np

from gnn_assembler.data.ingest import load_assembly
from gnn_assembler.data.samples import write_samples
from gnn_assembler.geometry.collision import inverse_transform_points, transform_points
from gnn_assembler.geometry.graph import build_contact_graph
from gnn_assembler.model.metrics import evaluate_sequence
from gnn_assembler.planning.search import plan_disassembly


def _samples(tmp_path: Path):
    write_samples(tmp_path / "samples")
    return tmp_path / "samples"


def test_slide_label_pulls_the_part_that_sticks_out() -> None:
    from gnn_assembler.assembly import Assembly, Part
    from gnn_assembler.geometry.collision import obb_from_bounds
    from gnn_assembler.geometry.meshutil import box_mesh
    from gnn_assembler.planning.physics import slide_disassembly

    base_v, base_f = box_mesh(np.zeros(3), np.array([2.0, 2.0, 2.0]))
    peg_v, peg_f = box_mesh(np.array([0.75, 0.75, 0.5]), np.array([1.25, 1.25, 3.0]))
    base = Part("base", base_v, base_f, [obb_from_bounds(base_v.min(0), base_v.max(0))])
    peg = Part("peg", peg_v, peg_f, [obb_from_bounds(peg_v.min(0), peg_v.max(0))])
    order = slide_disassembly(Assembly("overlap", [base, peg]))
    assert order[0][0] == 1
    assert order[0][1][2] == 1.0


def test_stack_removes_top_down(tmp_path: Path) -> None:
    assembly = load_assembly(_samples(tmp_path) / "multi_stack")
    graph = build_contact_graph(assembly)
    steps = plan_disassembly(assembly, graph)
    order = [assembly.parts[step.part_index].name for step in steps]
    assert order == ["top", "mid", "base"]
    assert all(step.motion.kind == "translate" for step in steps)


def test_peg_lifts_out_before_the_base(tmp_path: Path) -> None:
    assembly = load_assembly(_samples(tmp_path) / "peg_hole")
    steps = plan_disassembly(assembly, build_contact_graph(assembly))
    assert assembly.parts[steps[0].part_index].name == "peg"
    assert steps[0].motion.angle == 0.0
    assert steps[0].motion.direction[2] > 0.5


def test_rotational_collar_uses_a_turn(tmp_path: Path) -> None:
    assembly = load_assembly(_samples(tmp_path) / "rotational")
    steps = plan_disassembly(assembly, build_contact_graph(assembly))
    assert assembly.parts[steps[0].part_index].name == "collar"
    assert abs(steps[0].motion.angle) > 0.5


def test_extraction_roundtrip_and_metrics(tmp_path: Path) -> None:
    assembly = load_assembly(_samples(tmp_path) / "multi_stack")
    graph = build_contact_graph(assembly)
    steps = plan_disassembly(assembly, graph)
    for step in steps:
        original = assembly.parts[step.part_index].vertices
        extracted = transform_points(original, step.motion, 1.0)
        restored = inverse_transform_points(extracted, step.motion, 1.0)
        assert np.allclose(restored, original, atol=1e-6)
    scd, connectivity = evaluate_sequence(assembly, graph, steps)
    assert scd < 1e-5
    assert connectivity == 1.0
