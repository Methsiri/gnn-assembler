# gnn_assembler/planning

Decides the disassembly order. The network only changes which part is tried first. A move is kept only when the checker accepts it.

## Mechanism

### Physics check

Parts are treated as oriented boxes, not a full rigid-body engine. A removal is kept when all three pass:

1. **The part can travel out.** Try the six world axes (±X, ±Y, ±Z). Prismatic joints also try the joint axis. Revolute joints try a 90° or 180° turn then a lift, and a helical turn-and-lift. Distance is just far enough to clear the other boxes.
2. **The path does not hit anything.** Along that motion the moving boxes must not overlap the remaining parts, and the part must not pass below the ground.
3. **What remains stays supported.** Every leftover part must still rest on the ground or on another remaining part. A floating part makes the move invalid.

If no part has such a motion, the assembly is not physics-labeled.

### Slide fallback (training only)

When the box checker fails, `slide_disassembly` still writes an order: at each step, pull the part that sticks farthest out of the others, along the world axis of that protrusion. Log lines look like:

```text
slide-labeled 6050/8776 (6034 finished) 13152 (2 steps 0:-x 1:+z)
```

Those examples train the network. They are not used when scoring SCD / CA after training.

### Search

Breadth-first search over which part to remove. The GNN (or height heuristic) only ranks candidates. If the search visits too many states, it falls back to taking the first feasible part at each step. `reverse_sequence` flips the order for assembly: the last part removed is the first part inserted. Stored motions stay as extractions from the seated pose; callers negate direction and angle for insertion.

## Files

| File | What it does |
| --- | --- |
| `physics.py` | Propose motions, `motion_is_feasible`, `find_removal_motion`, `slide_disassembly`. |
| `search.py` | Rank parts, BFS / greedy disassembly, `reverse_sequence`, `PlanError`. |

## Examples

| Assembly | Typical result |
| --- | --- |
| `stack` | Remove `top` → `mid` → `base`. |
| `peg_hole` | Peg lifts along +Z, then the base is free. |
| `rotational` | Collar turns, then lifts (revolute). |
| Two-part research mesh with overlapping boxes | Physics fails → slide label such as `1:+y 0:+z`. |
