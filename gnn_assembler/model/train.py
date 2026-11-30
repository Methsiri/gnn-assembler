"""Supervise the removal network with physics-generated labels."""

from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from gnn_assembler.assembly import Assembly
from gnn_assembler.geometry.graph import FEATURE_DIM, build_contact_graph, featurize_state
from gnn_assembler.model.gnn import RemovalGNN, select_device
from gnn_assembler.model.metrics import evaluate_sequence
from gnn_assembler.planning.physics import slide_disassembly
from gnn_assembler.planning.search import PlanError, plan_disassembly


@dataclass
class TrainResult:
    losses: list[float]
    scd: float
    connectivity: float
    path: Path
    log_path: Path
    skipped: int


def collect_examples(
    assemblies: list[Assembly],
    record: _RunLog,
    workers: int,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], list[Assembly]]:
    examples: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    labeled: list[Assembly] = []
    physics_labeled: list[Assembly] = []
    slide_count = 0
    total = len(assemblies)
    record(f"Labeling {total} assemblies with the physics planner ({workers} workers)")
    labeled_rows = _label_all(assemblies, record, workers)
    for assembly, kind, row_examples in labeled_rows:
        if kind == "physics":
            physics_labeled.append(assembly)
        else:
            slide_count += 1
        examples.extend(row_examples)
        labeled.append(assembly)
    if not examples:
        raise ValueError(f"No training examples could be labeled. See {record.path}")
    record(
        f"Labeled {len(labeled)}/{total} assemblies "
        f"({len(physics_labeled)} by physics, {slide_count} by slide). "
        f"Skipped {total - len(labeled)}."
    )
    return examples, physics_labeled


def train_model(
    assemblies: list[Assembly],
    *,
    epochs: int = 20,
    out: str | Path = "checkpoints/heuristic.pt",
    device: str | None = None,
    workers: int | None = None,
    seed: int = 0,
    lr: float = 1e-3,
    log: bool = False,
) -> TrainResult:
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    torch.manual_seed(seed)
    np.random.seed(seed)
    chosen = select_device(device)
    path = Path(out)
    record = _RunLog(path.with_suffix(".log"), console=log)
    pool = _worker_count(workers)
    try:
        record(f"Training on {len(assemblies)} assemblies ({chosen})")
        examples, labeled = collect_examples(assemblies, record, pool)
        model = RemovalGNN(FEATURE_DIM).to(chosen)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.BCEWithLogitsLoss()
        history: list[float] = []
        model.train()
        record(f"Fitting {len(examples)} labeled steps for {epochs} epochs")
        for epoch in range(1, epochs + 1):
            total = 0.0
            for features, adjacency, target in examples:
                optimizer.zero_grad()
                logits = model(
                    torch.tensor(features, dtype=torch.float32, device=chosen),
                    torch.tensor(adjacency, dtype=torch.float32, device=chosen),
                )
                loss = loss_fn(logits, torch.tensor(target, dtype=torch.float32, device=chosen))
                loss.backward()
                optimizer.step()
                total += float(loss.detach().cpu())
            mean_loss = total / len(examples)
            history.append(mean_loss)
            record(f"  epoch {epoch}/{epochs} loss {mean_loss:.4f}")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"state_dict": model.state_dict(), "in_dim": FEATURE_DIM, "hidden": model.hidden},
            path,
        )
        record(f"Saved {path}. Scoring the assemblies the physics checker accepted")
        if labeled:
            scd, connectivity, score_skips = evaluate_loaded(labeled, model, chosen, record, pool)
        else:
            scd, connectivity, score_skips = 0.0, 0.0, 0
            record("  no physics-feasible assemblies to score")
        skipped = len(assemblies) - len(labeled) + score_skips
        record(f"Done. Skipped {skipped}. Log {record.path}")
        return TrainResult(history, scd, connectivity, path, record.path, skipped)
    finally:
        record.close()


def evaluate_loaded(
    assemblies: list[Assembly],
    model: RemovalGNN,
    device: torch.device,
    record: _RunLog,
    workers: int,
) -> tuple[float, float, int]:
    record(f"Scoring with {workers} workers")
    rows = _score_all(assemblies, model, device, record, workers)
    scds = [scd for scd, _connectivity in rows]
    cas = [connectivity for _scd, connectivity in rows]
    if not scds:
        raise ValueError(f"No assemblies could be scored. See {record.path}")
    return float(np.mean(scds)), float(np.mean(cas)), len(assemblies) - len(scds)


def _worker_count(workers: int | None) -> int:
    if workers is None or workers < 1:
        return max(1, os.cpu_count() or 1)
    return workers


def _quiet_threads() -> None:
    torch.set_num_threads(1)


def _label_one(index: int, assembly: Assembly) -> tuple[int, str, str, list]:
    _quiet_threads()
    try:
        graph = build_contact_graph(assembly)
    except (ValueError, RuntimeError) as exc:
        return index, "skip", f"{assembly.assembly_id}: {type(exc).__name__}: {exc}", []
    try:
        disassembly = plan_disassembly(assembly, graph, model=None)
        order = [step.part_index for step in disassembly]
        kind = "physics"
        detail = f"{assembly.assembly_id} ({len(order)} steps)"
    except PlanError:
        slides = slide_disassembly(assembly)
        order = [part_index for part_index, _direction in slides]
        kind = "slide"
        detail = f"{assembly.assembly_id} ({len(order)} steps {_format_slides(assembly, slides)})"
    examples: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    remaining = set(range(len(assembly.parts)))
    for part_index in order:
        features, adjacency, indices = featurize_state(assembly, graph, remaining)
        target = np.zeros(len(indices), dtype=np.float32)
        target[indices.index(part_index)] = 1.0
        examples.append((features, adjacency, target))
        remaining.remove(part_index)
    return index, kind, detail, examples


def _label_all(
    assemblies: list[Assembly],
    record: _RunLog,
    workers: int,
) -> list[tuple[Assembly, str, list]]:
    total = len(assemblies)
    finished: list[tuple[str, str, list] | None] = [None] * total
    if workers == 1:
        for index, assembly in enumerate(assemblies):
            _store_label(finished, record, total, _label_one(index, assembly), done=index + 1)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=_SPAWN) as pool:
            futures = [pool.submit(_label_one, index, assembly) for index, assembly in enumerate(assemblies)]
            done = 0
            for future in as_completed(futures):
                done += 1
                _store_label(finished, record, total, future.result(), done=done)
    rows: list[tuple[Assembly, str, list]] = []
    for assembly, slot in zip(assemblies, finished):
        if slot is None or slot[0] == "skip":
            continue
        rows.append((assembly, slot[0], slot[2]))
    return rows


def _store_label(
    finished: list,
    record: _RunLog,
    total: int,
    result: tuple[int, str, str, list],
    done: int,
) -> None:
    index, kind, detail, examples = result
    finished[index] = (kind, detail, examples)
    number = index + 1
    if kind == "skip":
        record(f"  skipped {number}/{total} ({done} finished): {detail}")
        return
    name = "labeled" if kind == "physics" else "slide-labeled"
    record(f"  {name} {number}/{total} ({done} finished) {detail}")


def _score_init(payload: dict) -> None:
    global _WORKER_MODEL
    _quiet_threads()
    model = RemovalGNN(in_dim=int(payload["in_dim"]), hidden=int(payload["hidden"]))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    _WORKER_MODEL = model


def _score_one(index: int, assembly: Assembly) -> tuple[int, float | None, float | None, str | None]:
    try:
        graph = build_contact_graph(assembly)
        disassembly = plan_disassembly(assembly, graph, model=_WORKER_MODEL, device="cpu")
        scd, connectivity = evaluate_sequence(assembly, graph, disassembly)
    except (PlanError, ValueError, RuntimeError) as exc:
        return index, None, None, f"{type(exc).__name__}: {exc}"
    return index, float(scd), float(connectivity), None


def _score_all(
    assemblies: list[Assembly],
    model: RemovalGNN,
    device: torch.device,
    record: _RunLog,
    workers: int,
) -> list[tuple[float, float]]:
    total = len(assemblies)
    if workers == 1:
        rows: list[tuple[float, float] | None] = []
        for index, assembly in enumerate(assemblies, start=1):
            try:
                graph = build_contact_graph(assembly)
                disassembly = plan_disassembly(assembly, graph, model=model, device=str(device))
                scd, connectivity = evaluate_sequence(assembly, graph, disassembly)
            except (PlanError, ValueError, RuntimeError) as exc:
                record(f"  skipped score {index}/{total} {assembly.assembly_id}: {type(exc).__name__}: {exc}")
                rows.append(None)
                continue
            rows.append((float(scd), float(connectivity)))
            record(f"  scored {index}/{total} {assembly.assembly_id} SCD {scd:.6f} CA {connectivity:.3f}")
        return [row for row in rows if row is not None]

    payload = {
        "in_dim": model.in_dim,
        "hidden": model.hidden,
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
    }
    scored: list[tuple[float, float] | None] = [None] * total
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=_SPAWN, initializer=_score_init, initargs=(payload,)
    ) as pool:
        futures = [pool.submit(_score_one, index, assembly) for index, assembly in enumerate(assemblies)]
        done = 0
        for future in as_completed(futures):
            index, scd, connectivity, error = future.result()
            done += 1
            number = index + 1
            assembly = assemblies[index]
            if error is not None:
                record(f"  skipped score {number}/{total} {assembly.assembly_id} ({done} finished): {error}")
                continue
            assert scd is not None and connectivity is not None
            scored[index] = (scd, connectivity)
            record(
                f"  scored {number}/{total} {assembly.assembly_id} ({done} finished) "
                f"SCD {scd:.6f} CA {connectivity:.3f}"
            )
    return [row for row in scored if row is not None]


_WORKER_MODEL: RemovalGNN | None = None
_SPAWN = multiprocessing.get_context("spawn")


def _format_slides(assembly: Assembly, slides: list[tuple[int, np.ndarray]]) -> str:
    names = ("x", "y", "z")
    pieces: list[str] = []
    for part_index, direction in slides:
        axis = int(np.argmax(np.abs(direction)))
        sign = "+" if float(direction[axis]) >= 0.0 else "-"
        pieces.append(f"{assembly.parts[part_index].name}:{sign}{names[axis]}")
    return " ".join(pieces)


class _RunLog:
    def __init__(self, path: Path, *, console: bool) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._console = console
        self._file = path.open("w", encoding="utf-8")

    def __call__(self, message: str) -> None:
        self._file.write(message + "\n")
        self._file.flush()
        if self._console:
            print(message, flush=True)

    def close(self) -> None:
        self._file.close()


def load_model(path: str | Path, device: str | None = None) -> tuple[RemovalGNN, torch.device]:
    chosen = select_device(device)
    try:
        blob = torch.load(path, map_location=chosen, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=chosen)
    model = RemovalGNN(in_dim=int(blob.get("in_dim", FEATURE_DIM)), hidden=int(blob.get("hidden", 32)))
    model.load_state_dict(blob["state_dict"])
    model.to(chosen)
    model.eval()
    return model, chosen
