# data

Local datasets. This folder is for meshes you train and plan on. The code that reads them lives in `gnn_assembler/data`. Nothing in this folder is required for the built-in samples.

## What belongs here

Large research sets are unzipped here (or under `gnn_assembler/data/` in this checkout). Each child of the dataset root is one assembly of already-posed meshes.

| Set | Typical size | Parts | Role |
| --- | --- | --- | --- |
| Two-part (`joint_assembly`) | ~221 MB | 2 | Current full training run (8776 assemblies). |
| Rotational | ~5.4 MB | 2 | Collars / bayonet-style turns. Optional; the `samples/rotational` toy covers the idea. |
| Multi-part | ~778 MB | 3+ | Longer sequences and richer dependency trees. Train after the two-part checkpoint exists. |

Much of that data is derived from the Fusion 360 Gallery dataset and stays under that license. This project does not download it.

## joint_assembly layout

```text
data/joint_assembly/
  00000/
    0.obj
    1.obj
  00001/
    ...
```

In this repository the same set may also live at:

```text
gnn_assembler/data/joint_assembly/joint_assembly/
```

`--data` and `--dir` must point at the folder whose children are `00000`, `00001`, and the rest.

## Commands

```bash
# Train (labels every assembly, then fits the GNN, then scores physics-accepted ones)
python -m gnn_assembler train --data gnn_assembler/data/joint_assembly/joint_assembly --epochs 20 --out checkpoints/heuristic.pt

# Plan one assembly into a SMOS 3MF
python -m gnn_assembler plan --dir gnn_assembler/data/joint_assembly/joint_assembly --id 00000 --checkpoint checkpoints/heuristic.pt --output 00000.3mf
```

On a Spark / Linux box, the same train command runs from `/home/am3/gnn_assembler` after install. Labeling uses all CPU cores; the GPU is used for the short network fit when CUDA is available. Watch `checkpoints/heuristic.log`.

A mesh with no `assembly.json` is one bounding box. For interlocking parts, add boxes in `assembly.json`. The zip and extracted folders are gitignored.
