# samples/multi_stack

Three stacked blocks. Assembly id: `stack`. The folder name and the id differ on purpose: the command uses the id.

`base.obj`, `mid.obj`, and `top.obj` sit on each other, each smaller than the one below. `assembly.json` marks both contacts as prismatic along Z.

## Mechanism

The only stable disassembly is `top`, then `mid`, then `base`. Pulling a lower block out first leaves the block above it unsupported. The forward task order is `base`, `mid`, `top`. Each later task lists the block it sits on as a prerequisite.

| Task | Part | Sequence | Prerequisites |
| --- | --- | --- | --- |
| T1 | base | 0 | none |
| T2 | mid | 1 | T1 |
| T3 | top | 2 | T2 |

Validate in SMOS: Home → Load Job → Task Management and Direct Dependency Tree Lite (T1 → T2 → T3).

## Example

```bash
python -m gnn_assembler plan --dir samples --id stack --checkpoint checkpoints/heuristic.pt --output stack.3mf
```
