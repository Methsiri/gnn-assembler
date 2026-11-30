# scripts

Helpers that run outside the Python package.

## train-on-spark.ps1

Copies this repository to a Spark PC over SSH/SCP by IPv4 and starts training under `/home/am3/gnn_assembler`.

Ollama on that machine is not used. Training is the local PyTorch run (`gnn_assembler train`). Labeling uses CPU cores; the short network fit uses CUDA when PyTorch sees a GPU.

```powershell
.\scripts\train-on-spark.ps1 -SparkIp 192.168.7.105 -SparkUser am3
```

Defaults:

| Parameter | Default |
| --- | --- |
| `SparkUser` | `am3` |
| `RemoteDir` | `/home/am3/gnn_assembler` |
| `Data` | `gnn_assembler/data/joint_assembly/joint_assembly` |
| `Epochs` | `20` |

The dataset folder must exist on this PC before the script runs. Watch the remote job with:

```bash
tail -f /home/am3/gnn_assembler/checkpoints/heuristic.log
```

If you are already logged into the Spark and the files are there, you can start training without the PowerShell script:

```bash
cd /home/am3/gnn_assembler
source .venv/bin/activate
python -m gnn_assembler train --data gnn_assembler/data/joint_assembly/joint_assembly --epochs 20 --out checkpoints/heuristic.pt
```
