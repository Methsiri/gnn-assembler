# tests

Pytest checks for the pipeline. They build the sample assemblies in a temporary directory, so they do not need `joint_assembly` or a GPU.

## What is covered

| File | What it checks |
| --- | --- |
| `test_geometry.py` | Subdivision increases the vertex count and keeps `assembly.json`. The stack, peg, and collar graphs get the expected contacts and joint types. |
| `test_planning.py` | Removal order for the stack and the peg, a non-zero turn on the collar, a round trip that brings every vertex back to the designed pose (SCD near 0, CA 1), and the slide rule pulling the protruding peg along +Z. |
| `test_model.py` | The network emits one score per part. A two-epoch training run (one worker) writes a checkpoint that still plans the stack. |
| `test_job.py` | SMOS sequence / prerequisites in `Tasks.xml` and build-item metadata, G-code under both attachment folders, and a `.3mf` that contains the model, OPC relationships, and tasks. Also runs the `plan` command. |

## Run

```bash
python -m pytest
```

From the repository root after `pip install -e ".[dev]"`.
