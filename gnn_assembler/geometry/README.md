# gnn_assembler/geometry

Turns part meshes into a contact graph the network and the planner can both read.

## Mechanism

1. **Subdivide.** Midpoint-split every triangle so contact sampling is denser. Collision boxes are not subdivided.
2. **Contact graph.** Each part is a node. An edge exists when two parts touch or nearly touch.
3. **Joint type.** From `assembly.json` when present; otherwise from geometry:
   - free separating translation → `prismatic`
   - wrapped pair that cannot translate → `revolute`
   - locked pair → `rigid`
4. **Node features.** `featurize_state` builds a **17-number** vector per remaining part:
   - centroid (3), bbox size (3), volume (1), contact degree (1)
   - joint multi-hot for rigid / revolute / prismatic (3)
   - mesh center of gravity (3), scaled like the other positions
   - unit direction from the largest ground-facing face to that center (3)

Positions are scaled by the full assembly diagonal. Gravity features group coplanar downward triangles into one face and pick the largest of those faces. If no usable face exists, the direction falls back to straight down (`[0, 0, -1]`).

## Files

| File | What it does |
| --- | --- |
| `meshutil.py` | Box meshes, `.obj` / `.stl` I/O with Trimesh, mesh-to-mesh distance. |
| `subdivide.py` | Midpoint subdivision; `subdivide_batch` rewrites a dataset and copies `assembly.json`. |
| `collision.py` | Oriented-box overlap, support on ground or another part, and rigid motions: translation, helix, turn-then-lift. |
| `graph.py` | Contact graph, joint inference, `FEATURE_DIM = 17`, `featurize_state`. |

## Examples

```bash
python -m gnn_assembler subdivide --source samples/multi_stack --target /tmp/stack_dense --levels 1
```

For the stack sample, the graph connects `base`–`mid` and `mid`–`top`. For the peg in a pocket, the peg lifts along Z. For the rotational collar, a tooth blocks a straight lift, so the joint is treated as revolute.
