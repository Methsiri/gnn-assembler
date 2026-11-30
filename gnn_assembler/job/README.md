# gnn_assembler/job

Serializes the forward assembly into a 3MF job that SMOS can open.

## Mechanism

SMOS does **not** invent sequence from the meshes alone, and it does **not** read a custom task schema as the graph source. On Load Job it reads each build item in `3D/3dmodel.model` and looks for metadata in the `https://gnn_assembley` namespace:

| Key | Meaning |
| --- | --- |
| `taskid` | `T1`, `T2`, … |
| `sequence` | Sequence number (0 for a root task) |
| `prerequisite_tasks` | Comma-separated task ids, e.g. `T1` or `T2,T3` |
| `process` | Written as `Finger2PickPlacingTask` |
| `canonical_gcode_filepath` / `gcode_filepath` | Paths under `Attachments/` |

`Attachments/Tasks.xml` is a readable copy of the same sequence and prerequisites. The Direct Dependency Tree Lite and the SEQUENCE / PREREQUISITE TASKS columns come from the loaded task objects, which are filled from build-item metadata.

A plain mesh-only 3MF (no SMOS metadata) makes SMOS invent blank tasks with sequence `-1` and prerequisite **None**. That is what the earlier screenshots showed before this exporter was aligned with `3d_pnp_training.3mf`.

### Sequence and prerequisites

Tasks are built in insertion order (disassembly reversed). Prerequisites are earlier tasks whose parts still contact the current part. Sequence is 0 when there are no prerequisites; otherwise one more than the deepest prerequisite.

Stack example:

| Task | Part | Sequence | Prerequisites |
| --- | --- | --- | --- |
| T1 | base | 0 | none |
| T2 | mid | 1 | T1 |
| T3 | top | 2 | T2 |

Bot, floor tile, material, and build plate stay empty unless set later in SMOS (Allocate Resources).

## Files

| File | What it does |
| --- | --- |
| `tasks_xml.py` | SMOS `<task>` list with `TaskID`, `SequenceNumber`, `PrerequisiteTasks`. |
| `threemf.py` | In-memory `.3mf` zip: model + SMOS build-item metadata, `Tasks.xml`, both G-code folders, OPC relationships. |

## Example

```bash
python -m gnn_assembler plan --dir samples --id stack --checkpoint checkpoints/heuristic.pt --output stack.3mf
```

In SMOS: Home ribbon → **Load Job** → open `stack.3mf`. Check Task Management (sequence and prerequisites) and **Direct Dependency Tree Lite** (T1 → T2 → T3 linked).
