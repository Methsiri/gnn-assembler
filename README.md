# gnn-assembler

Plan a physically feasible assembly sequence from part meshes and pack it as a [3MF](https://3mf.io/) job. A small graph network ranks which part to remove next. A geometric checker accepts or rejects that extraction. The confirmed disassembly is time-reversed into the forward assembly, then written as `Tasks.xml`, one G-code file per step, and a 3D model bound together by Open Packaging Conventions relationships.

The pipeline follows the same assembly-by-disassembly idea as physics-based sequence planning: subdivide meshes, build a contact graph, learn a removal heuristic, search with that heuristic, then reverse the path. Shape Chamfer Distance (SCD) and Connectivity Accuracy (CA) score the seated result. It does not download external datasets, provision a cluster, or reimplement a differentiable rigid-body engine.

## Stages

1. **Ingest.** `gnn-assemble generate-samples` writes three assemblies: `samples/peg_hole` (a peg in a pocket), `samples/rotational` (a bayonet collar on a shaft), and `samples/multi_stack` (id `stack`, three blocks). Any directory of world-frame `.obj` or `.stl` files is also an assembly. Optional `assembly.json` records mass, oriented-box collision primitives, and joint overrides (`rigid`, `revolute`, `prismatic`).
2. **Subdivide and build the contact graph.** `gnn-assemble subdivide` midpoint-splits every triangle so contact sampling is denser. Parts become graph nodes. An edge is a near or touching pair. Joint type comes from `assembly.json` when present, otherwise from geometry: a free separating translation is prismatic, a wrapped pair that cannot translate is revolute, and a locked pair is rigid.
3. **Train the removal heuristic.** `gnn-assemble train` labels the next removable part with the physics search (or a slide fallback when boxes cannot separate). Labeling and scoring run across all CPU cores. A two-layer message-passing network is then fit with binary cross-entropy. CUDA is used for the short fit when it is available. The checkpoint is optional at plan time; without it, higher parts are tried first.
4. **Search and reverse.** Breadth-first search tries parts in heuristic order. A move is kept only when the part sweeps out without penetrating the rest and the remainder stays supported. Revolute joints try a rotation about the joint axis followed by a lift, then a simultaneous helical sweep. The disassembly is reversed to build the part: later extractions are inserted first, with direction and angle negated.
5. **Trajectories and G-code.** Each insertion is an approach, an align, and a seat. A fixed linear map adds a small residual to the approach point. Every step is written twice, as `Attachments/gcode/<uuid>_T#.gcode` and `Attachments/canonical-gcode/<uuid>_T#.gcode` (`G21`, `G90`, one rapid, then linear moves).
6. **Task DAG.** `Attachments/Tasks.xml` has one SMOS `<task>` per part, with `SequenceNumber` and `PrerequisiteTasks`. The same fields are written on each build item in `3D/3dmodel.model` under the `https://am3lab.org/SMOS` namespace, which is what SMOS reads when it opens the file.
7. **3MF package.** The archive is built in memory with deflated ZIP entries: `3D/3dmodel.model`, `[Content_Types].xml`, `_rels/.rels`, and `3D/_rels/3dmodel.model.rels` linking the task XML and both G-code copies to the model.

## Install

```bash
pip install -e ".[dev]"
```

`environment.yml` is the same set of dependencies for a Conda environment (Python 3.11, NumPy, PyTorch, Trimesh, pytest).

## Commands

```bash
gnn-assemble generate-samples --out samples
gnn-assemble subdivide --source samples/multi_stack --target /tmp/stack_dense --levels 1
gnn-assemble train --data samples --epochs 20 --out checkpoints/heuristic.pt
gnn-assemble plan --dir samples --id stack --output stack.3mf
gnn-assemble plan --dir samples --id rotational --checkpoint checkpoints/heuristic.pt --output rotational.3mf
```

`plan` prints the disassembly, the forward assembly, SCD, and CA. A feasible reverse of a checked plan sits on the designed geometry, so SCD is near zero and CA is 1 on these samples. CA uses a threshold of `0.01` times the assembly diagonal.

## Train and test

Run these from the repository root. `python -m gnn_assembler` works when the `gnn-assemble` script is not on `PATH`.

Confirm progress on the built-in samples:

```bash
python -m gnn_assembler generate-samples --out samples
python -m gnn_assembler train --data samples --epochs 2 --out checkpoints/heuristic.pt
python -m gnn_assembler plan --dir samples --id stack --checkpoint checkpoints/heuristic.pt --output stack.3mf
```

Train on the joint assemblies, then plan one of them. `--data` and `--dir` must be the folder whose children are the numbered assemblies (`00000`, `00001`, and the rest). In this checkout that folder is `gnn_assembler/data/joint_assembly/joint_assembly` (8776 two-part assemblies). Training prints each labeled assembly (`labeled` or `slide-labeled`), a loss after every epoch, then a score for each physics-accepted assembly. The log is `checkpoints/heuristic.log`. Labeling is the slow part; it uses every CPU core.

```bash
python -m gnn_assembler train --data gnn_assembler/data/joint_assembly/joint_assembly --epochs 20 --out checkpoints/heuristic.pt
python -m gnn_assembler plan --dir gnn_assembler/data/joint_assembly/joint_assembly --id 00000 --checkpoint checkpoints/heuristic.pt --output 00000.3mf
```

A finished two-part run looks like: all 8776 labeled (e.g. ~1425 by physics, ~7351 by slide), 20 epochs ending near loss 0.06, then SCD 0 and CA 1 on the physics-accepted set. Open the planned `.3mf` in SMOS with Home → Load Job and check SEQUENCE, PREREQUISITE TASKS, and Direct Dependency Tree Lite.

Run the unit tests:

```bash
python -m pytest
```

`scripts/train-on-spark.ps1` copies this repo to a Spark PC at `/home/am3/gnn_assembler` by IP and starts the same train command there.

## Folders

Each directory has a `README.md` for what belongs there.

| Path | Role |
| --- | --- |
| `gnn_assembler/` | Package and command line. |
| `gnn_assembler/data/` | Mesh loading and sample generation. |
| `gnn_assembler/geometry/` | Subdivision, collision, and the contact graph. |
| `gnn_assembler/model/` | Removal network, training, SCD, and CA. |
| `gnn_assembler/planning/` | Feasibility checks and the disassembly search. |
| `gnn_assembler/execution/` | Insertion waypoints and G-code. |
| `gnn_assembler/job/` | `Tasks.xml` and the 3MF package. |
| `samples/` | Built-in peg, collar, and stack assemblies. |
| `data/` | Intended place for your own datasets. See `data/README.md`. |
| `gnn_assembler/data/joint_assembly/joint_assembly/` | Numbered two-part assemblies used by the train and plan commands above. |
| `tests/` | Pytest coverage for the stages above. |
| `checkpoints/` | Created by `train`. Holds `heuristic.pt` and `heuristic.log`. Not committed. See `checkpoints/README.md`. |
| `scripts/` | Remote helpers such as `train-on-spark.ps1`. |

## External meshes

The two-part, rotational, and multi-part research sets often cited with this problem are about 221.1MB, 5.4MB, and 778.4MB. A large part of that data is derived from the Fusion 360 Gallery dataset and stays under that license. This project does not download it. Point `--dir` at a local folder whose children are assemblies of already-posed meshes. Add `assembly.json` boxes when a part is concave; otherwise each mesh is treated as one bounding box.
