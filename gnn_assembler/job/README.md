# gnn_assembler/job

Serializes the forward assembly into the job file a manufacturing tool can open.

| File | What it does |
| --- | --- |
| `tasks_xml.py` | Builds one SMOS `<task>` per part in insertion order. Each task has `TaskID` (`T1`, `T2`, …), `SequenceNumber` (0 for a part with nothing under it, otherwise one more than its deepest prerequisite), and `PrerequisiteTasks` for earlier tasks whose parts it touches. |
| `threemf.py` | Builds the `.3mf` zip in memory with deflated entries. `3D/3dmodel.model` holds the part meshes and the same sequence and prerequisite fields on each build item, in the `https://am3lab.org/SMOS` namespace SMOS reads on import. G-code is stored under `Attachments/gcode` and `Attachments/canonical-gcode`. |
