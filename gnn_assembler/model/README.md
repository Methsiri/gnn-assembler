# gnn_assembler/model

The learned hint for which part to remove next, plus the scores reported after a plan. This is why the project is named **GNN** (graph neural network): each part is a node, contacts are edges, and message passing mixes neighbor features before scoring.

## Mechanism

### Network (`RemovalGNN`)

1. Encode each part’s 17 features into a hidden vector (size 32).
2. Two rounds of **neighbor-mean** message passing: each part concatenates its own state with the average of its neighbors, then a linear layer + ReLU.
3. One score per remaining part.

Without a checkpoint, planning still works: taller parts are tried first, and physics still accepts or rejects the move.

### Training

1. **Label.** For every assembly, the physics planner finds a removal order. If the box checker cannot separate the parts, the **slide** rule still writes an order (pull the part that sticks farthest out). Each step becomes a training example: current remaining parts → one-hot correct next part.
2. **Fit.** Binary cross-entropy (`BCEWithLogitsLoss`) on those categorical 0/1 targets for 20 epochs by default. CUDA is used when available; the long work is labeling on the CPU.
3. **Parallel workers.** Labeling and scoring use a process pool across all CPU cores (`ProcessPoolExecutor`). The log prints `(N finished)` as workers complete.
4. **Score.** Only assemblies the physics checker accepted are scored with SCD and CA. Slide-labeled assemblies train the network but are counted as skipped in the final summary.

Labels live only in memory for one run. They are not written to disk, so a restarted `train` labels every assembly again. Labels from a two-part set do not apply to a multi-part set.

### Metrics

| Metric | Meaning |
| --- | --- |
| **SCD** (Shape Chamfer Distance) | Bidirectional mean nearest-vertex distance between the designed mesh and the mesh after extract-and-restore. Near 0 means parts land back on the design. |
| **CA** (Connectivity Accuracy) | Fraction of contact pairs that stay within `0.01` times the assembly diagonal. 1.0 means every designed contact is kept. |

## Files

| File | What it does |
| --- | --- |
| `gnn.py` | `RemovalGNN` and `select_device` (CUDA when present). |
| `train.py` | Parallel labeling (physics + slide), BCE fit, scoring, `checkpoints/heuristic.pt`. |
| `metrics.py` | SCD and CA. |

## Example (two-part research set on Spark)

```text
Labeled 8776/8776 assemblies (1425 by physics, 7351 by slide). Skipped 0.
Fitting 17552 labeled steps for 20 epochs
  epoch 1/20 loss 0.1344
  ...
  epoch 20/20 loss 0.0631
Saved checkpoints/heuristic.pt. Scoring the assemblies the physics checker accepted
  scored ... SCD 0.000000 CA 1.000
Done. Skipped 7351.
```

```bash
python -m gnn_assembler train --data gnn_assembler/data/joint_assembly/joint_assembly --epochs 20 --out checkpoints/heuristic.pt
```

Watch progress: `tail -f checkpoints/heuristic.log`. The run is finished when the log ends with `Saved checkpoints/heuristic.pt` and `Done.`
