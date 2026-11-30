# gnn_assembler

Python package for the whole pipeline. `python -m gnn_assembler` and the `gnn-assemble` command both enter through `cli.py`.

## Goal

Take part meshes that are already posed in the finished assembly, find a physically feasible order to pull them apart, reverse that order into a build sequence, and pack the sequence as a 3MF job that SMOS can open with sequence numbers and prerequisite links.

## Files

| File | What it does |
| --- | --- |
| `cli.py` | Commands: `generate-samples`, `subdivide`, `train`, `plan`. |
| `pipeline.py` | One planning run: subdivide, search, write tasks, pack a `.3mf`. |
| `assembly.py` | Shared types: a part mesh, its collision boxes (`OBB`), and an assembly. |

## Stages (child folders)

| Folder | Role |
| --- | --- |
| `data/` | Load meshes and write the built-in samples. |
| `geometry/` | Subdivide meshes and build the contact graph (17 features per part). |
| `model/` | Graph neural network, parallel training, SCD / CA scores. |
| `planning/` | Propose removals, check them with oriented boxes, search for an order. |
| `execution/` | Turn a reversed path into waypoints and G-code. |
| `job/` | Write SMOS `Tasks.xml` and the 3MF archive. |

## Examples

```bash
# Built-in three-block stack → 3MF for SMOS
python -m gnn_assembler plan --dir samples --id stack --checkpoint checkpoints/heuristic.pt --output stack.3mf

# Train on the two-part research set (8776 assemblies)
python -m gnn_assembler train --data gnn_assembler/data/joint_assembly/joint_assembly --epochs 20 --out checkpoints/heuristic.pt
```

`plan` prints the disassembly order, the forward assembly order, SCD, and CA, then writes the `.3mf`.
