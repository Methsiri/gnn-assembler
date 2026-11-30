# gnn_assembler/execution

Hardware-facing path for one insertion. This is a fixed residual on the approach point, not a trained contact policy.

## Mechanism

1. Take the confirmed extraction motion from planning.
2. Sample the time-reversed path at three waypoints: free / approach, intermediate / align, and seated.
3. Add a small fixed sideways residual to the approach point only, so the part still finishes on its designed seat.
4. Render G-code: millimeters (`G21`), absolute (`G90`), one rapid (`G0`) to the approach, linear moves (`G1`) through the rest, then `M2`.

Each step is stored twice in the 3MF, matching the SMOS layout:

- `Attachments/gcode/<uuid>_T#.gcode` — machine G-code
- `Attachments/canonical-gcode/<uuid>_T#.gcode` — same body as the canonical copy for this exporter

Task ids are `T1`, `T2`, … in insertion order.

## Files

| File | What it does |
| --- | --- |
| `trajectory.py` | Sample reversed extraction; fixed residual on the approach. |
| `gcode.py` | `render_gcode` for one step’s waypoint list. |

## Example

For the stack, after reverse: insert `base` (T1), then `mid` (T2), then `top` (T3). Each gets its own UUID-named G-code pair under both folders above.
