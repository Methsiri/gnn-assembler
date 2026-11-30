# gnn_assembler/data

Loads assemblies from disk and writes the three tiny sample assemblies.

## Mechanism

One child folder is one assembly. Parts are `.obj` or `.stl` meshes already posed in the assembled world frame. Optional `assembly.json` adds mass, oriented-box collision primitives, and joint overrides (`rigid`, `revolute`, `prismatic`). Without that file, each mesh is treated as one axis-aligned bounding box, which is a weak collision shape for interlocking parts.

The assembly id is the `id` field in `assembly.json`, or the folder name when there is no JSON.

## Files

| File | What it does |
| --- | --- |
| `ingest.py` | `discover` reads a dataset directory. `find_assembly` / `load_assembly` open one folder. |
| `samples.py` | `write_samples` builds `samples/peg_hole`, `samples/rotational`, and `samples/multi_stack`. |

## Examples

```text
# Two-part research set (as used on the Spark)
gnn_assembler/data/joint_assembly/joint_assembly/
  00000/
    0.obj
    1.obj
  00001/
    ...
```

```bash
# Discover every child folder under a dataset root
python -m gnn_assembler train --data gnn_assembler/data/joint_assembly/joint_assembly --epochs 20 --out checkpoints/heuristic.pt

# Plan one numbered assembly
python -m gnn_assembler plan --dir gnn_assembler/data/joint_assembly/joint_assembly --id 00000 --checkpoint checkpoints/heuristic.pt --output 00000.3mf
```

Your own large datasets should also live under the repository `data/` folder. See `data/README.md` at the repository root. Large extracts are gitignored.
