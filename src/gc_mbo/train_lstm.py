from __future__ import annotations

import json
import gc
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from .binary import decompress_events, load_cadence
from .dataset import DatasetConfig, HORIZONS, MboSequenceDataset, NS_SECOND, TICK_NANO
from .model import EventStateLSTM


@dataclass
class TrainConfig:
    epochs: int = 5
    batch_size: int = 64
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    hidden: int = 64
    layers: int = 2
    dropout: float = 0.15
    grad_accum: int = 4
    num_workers: int = 0
    max_batches: int | None = None
    seed: int = 42


@dataclass(frozen=True)
class Shard:
    event_path: Path
    cadence_path: Path
    month: int | None
    split: str


def _month(path: Path) -> int | None:
    match = re.search(r"-(20\d{6})-", path.name)
    return int(match.group(1)[:6]) if match else None


def discover_shards(data_dir: Path) -> list[Shard]:
    out = []
    for event_path in sorted(data_dir.glob("*.events.bin.zst")):
        cadence_path = Path(str(event_path).replace(".events.bin.zst", ".cadence.bin.zst"))
        if not cadence_path.exists():
            raise FileNotFoundError(cadence_path)
        month = _month(event_path)
        split = "train" if month is not None and month <= 202605 else "validation" if month == 202606 else "test"
        out.append(Shard(event_path, cadence_path, month, split))
    if not out:
        raise FileNotFoundError(f"No *.events.bin.zst in {data_dir}")
    return out


def _cadence_indices_and_labels(cadence_path: Path, config: DatasetConfig) -> tuple[np.ndarray, np.ndarray]:
    c = load_cadence(cadence_path)
    ctx = config.context_seconds
    max_h = max(HORIZONS)
    if len(c) <= ctx + max_h:
        return np.empty(0, dtype=np.int64), np.empty((0, len(HORIZONS)), dtype=np.int64)
    idx = np.arange(ctx, len(c) - max_h, config.sample_every, dtype=np.int64)
    valid = (
        (c["ts"][idx] - c["ts"][idx - ctx] == ctx * NS_SECOND)
        & (c["ts"][idx + max_h] - c["ts"][idx] == max_h * NS_SECOND)
        & (c["symbol"][idx] == c["symbol"][idx - ctx])
        & (c["symbol"][idx] == c["symbol"][idx + max_h])
        & (c["bid_px"][idx] < c["ask_px"][idx])
    )
    idx = idx[valid]
    if config.max_samples and len(idx) > config.max_samples:
        idx = idx[np.linspace(0, len(idx) - 1, config.max_samples, dtype=np.int64)]
    now = (c["bid_px"][idx].astype(np.float64) + c["ask_px"][idx]) * 0.5
    labels = []
    for h in HORIZONS:
        future = (c["bid_px"][idx + h].astype(np.float64) + c["ask_px"][idx + h]) * 0.5
        delta = (future - now) / TICK_NANO
        labels.append(np.where(delta >= 1, 2, np.where(delta <= -1, 0, 1)))
    return idx, np.column_stack(labels).astype(np.int64)


def _weights_from_shards(shards: list[Shard], config: DatasetConfig) -> tuple[torch.Tensor, dict[str, int]]:
    counts = np.ones((len(HORIZONS), 3), dtype=np.float64)
    sizes: dict[str, int] = {"train": 0, "validation": 0, "test": 0}
    for shard in shards:
        _, labels = _cadence_indices_and_labels(shard.cadence_path, config)
        sizes[shard.split] += len(labels)
        if shard.split == "train":
            for h in range(len(HORIZONS)):
                counts[h] += np.bincount(labels[:, h], minlength=3)
    weights = 1.0 / np.sqrt(counts)
    weights /= weights.mean(axis=1, keepdims=True)
    return torch.tensor(weights, dtype=torch.float32), sizes


def _open_shard(shard: Shard, cache_dir: Path, config: DatasetConfig) -> tuple[MboSequenceDataset, Path]:
    raw_path = cache_dir / shard.event_path.name.replace(".bin.zst", ".bin")
    decompress_events(shard.event_path, raw_path)
    return MboSequenceDataset(raw_path, shard.cadence_path, config), raw_path


def _close_shard(dataset: MboSequenceDataset, raw_path: Path) -> None:
    dataset.close()
    del dataset
    gc.collect()
    if raw_path.exists():
        raw_path.unlink()


def prepare_shards(data_dir: Path, cache_dir: Path, dataset_config: DatasetConfig):
    event_files = sorted(data_dir.glob("*.events.bin.zst"))
    if not event_files:
        raise FileNotFoundError(f"No *.events.bin.zst in {data_dir}")
    groups: dict[str, list[MboSequenceDataset]] = {"train": [], "validation": [], "test": []}
    for event_path in event_files:
        cadence_path = Path(str(event_path).replace(".events.bin.zst", ".cadence.bin.zst"))
        if not cadence_path.exists():
            raise FileNotFoundError(cadence_path)
        raw_path = cache_dir / event_path.name.replace(".bin.zst", ".bin")
        decompress_events(event_path, raw_path)
        ds = MboSequenceDataset(raw_path, cadence_path, dataset_config)
        month = _month(event_path)
        split = "train" if month is not None and month <= 202605 else "validation" if month == 202606 else "test"
        groups[split].append(ds)
    if not groups["train"]:
        # Smoke mode: chronological split inside the only shard.
        all_ds = groups["test"] + groups["validation"]
        if len(all_ds) != 1:
            raise ValueError("Training months Oct-May are missing")
        ds = all_ds[0]
        n = len(ds)
        a, b = int(n * 0.70), int(n * 0.85)
        groups = {
            "train": [Subset(ds, range(0, a))],
            "validation": [Subset(ds, range(a, b))],
            "test": [Subset(ds, range(b, n))],
        }
    return groups


def _concat(items: list[Dataset]) -> Dataset:
    if not items:
        raise ValueError("Empty dataset split")
    return items[0] if len(items) == 1 else ConcatDataset(items)


def _class_weights(items: list[Dataset]) -> torch.Tensor:
    counts = np.ones((len(HORIZONS), 3), dtype=np.float64)
    for item in items:
        base = item.dataset if isinstance(item, Subset) else item
        if isinstance(item, Subset):
            idx = base.sample_indices[np.asarray(list(item.indices), dtype=np.int64)]
            labels = base.labels_for_indices(idx)
        else:
            labels = base.labels_for_indices()
        for h in range(len(HORIZONS)):
            counts[h] += np.bincount(labels[:, h], minlength=3)
    weights = 1.0 / np.sqrt(counts)
    weights /= weights.mean(axis=1, keepdims=True)
    return torch.tensor(weights, dtype=torch.float32)


def _loss(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    losses = [nn.functional.cross_entropy(logits[:, h], labels[:, h], weight=weights[h]) for h in range(len(HORIZONS))]
    return torch.stack(losses).mean()


def _classification_metrics(loss: float, total: int, confusion: np.ndarray) -> dict:
    correct = np.diagonal(confusion, axis1=1, axis2=2).sum(axis=1)
    support = confusion.sum(axis=2)
    predicted = confusion.sum(axis=1)
    recall = np.divide(
        np.diagonal(confusion, axis1=1, axis2=2),
        support,
        out=np.zeros_like(support, dtype=np.float64),
        where=support > 0,
    )
    precision = np.divide(
        np.diagonal(confusion, axis1=1, axis2=2),
        predicted,
        out=np.zeros_like(predicted, dtype=np.float64),
        where=predicted > 0,
    )
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(recall), where=(precision + recall) > 0)
    present = support > 0
    return {
        "loss": loss,
        "accuracy": (correct / max(total, 1)).tolist(),
        "balanced_accuracy": [float(recall[h, present[h]].mean()) for h in range(len(HORIZONS))],
        "macro_f1": [float(f1[h, present[h]].mean()) for h in range(len(HORIZONS))],
        "action_rate": ((predicted[:, 0] + predicted[:, 2]) / max(total, 1)).tolist(),
        "confusion": confusion.tolist(),
        "samples": total,
    }


@torch.no_grad()
def evaluate(model, loader, device, weights, max_batches=None):
    model.eval()
    total_loss = 0.0
    total = 0
    confusion = np.zeros((len(HORIZONS), 3, 3), dtype=np.int64)
    for batch_idx, (events, lengths, states, labels) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        events = events.to(device, non_blocking=True)
        states = states.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(events, lengths, states)
            loss = _loss(logits, labels, weights)
        pred = logits.argmax(dim=-1)
        total_loss += float(loss) * len(labels)
        total += len(labels)
        p = pred.cpu().numpy()
        y = labels.cpu().numpy()
        for h in range(len(HORIZONS)):
            np.add.at(confusion[h], (y[:, h], p[:, h]), 1)
    return _classification_metrics(total_loss / max(total, 1), total, confusion)


def _merge_eval(results: list[dict]) -> dict:
    total = sum(x["samples"] for x in results)
    confusion = np.sum([np.asarray(x["confusion"], dtype=np.int64) for x in results], axis=0)
    loss = sum(x["loss"] * x["samples"] for x in results) / max(total, 1)
    return _classification_metrics(loss, total, confusion)


def _evaluate_streaming(model, shards, cache_dir, dataset_config, config, device, weights):
    results = []
    for shard in shards:
        print(json.dumps({"stage": f"evaluate_{shard.split}", "month": shard.month}), flush=True)
        ds, raw_path = _open_shard(shard, cache_dir, dataset_config)
        loader = DataLoader(
            ds,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
        )
        results.append(evaluate(model, loader, device, weights, config.max_batches))
        del loader
        _close_shard(ds, raw_path)
    return _merge_eval(results)


def _train_streaming(
    shards: list[Shard],
    output_dir: Path,
    cache_dir: Path,
    dataset_config: DatasetConfig,
    config: TrainConfig,
) -> dict:
    train_shards = [x for x in shards if x.split == "train"]
    val_shards = [x for x in shards if x.split == "validation"]
    test_shards = [x for x in shards if x.split == "test"]
    if not train_shards or not val_shards or not test_shards:
        raise ValueError("Expected Oct-May train, June validation, July test shards")
    device = torch.device("cuda")
    weights, split_sizes = _weights_from_shards(shards, dataset_config)
    weights = weights.to(device)
    # Dimensions are stable and verified by tests.
    model = EventStateLSTM(
        event_dim=30,
        state_dim=49,
        hidden=config.hidden,
        layers=config.layers,
        dropout=config.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scaler = torch.amp.GradScaler("cuda")
    output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_loss = float("inf")

    for epoch in range(config.epochs):
        model.train()
        running = 0.0
        seen = 0
        for shard in train_shards:
            print(json.dumps({"stage": "train", "epoch": epoch + 1, "month": shard.month}), flush=True)
            ds, raw_path = _open_shard(shard, cache_dir, dataset_config)
            loader = DataLoader(
                ds,
                batch_size=config.batch_size,
                shuffle=True,
                drop_last=True,
                num_workers=0,
                pin_memory=True,
            )
            optimizer.zero_grad(set_to_none=True)
            pending_batches = 0
            for batch_idx, (events, lengths, states, labels) in enumerate(loader):
                if config.max_batches is not None and batch_idx >= config.max_batches:
                    break
                events = events.to(device, non_blocking=True)
                states = states.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(events, lengths, states)
                    loss = _loss(logits, labels, weights) / config.grad_accum
                scaler.scale(loss).backward()
                pending_batches += 1
                if pending_batches == config.grad_accum:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    pending_batches = 0
                running += float(loss.detach()) * config.grad_accum * len(labels)
                seen += len(labels)
            if pending_batches:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            del loader
            _close_shard(ds, raw_path)
        val = _evaluate_streaming(model, val_shards, cache_dir, dataset_config, config, device, weights)
        row = {"epoch": epoch + 1, "train_loss": running / max(seen, 1), "validation": val}
        history.append(row)
        print(json.dumps(row))
        if val["loss"] < best_loss:
            best_loss = val["loss"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "dataset_config": asdict(dataset_config),
                    "train_config": asdict(config),
                    "event_dim": 30,
                    "state_dim": 49,
                    "horizons": HORIZONS,
                },
                output_dir / "best_lstm.pt",
            )
    checkpoint = torch.load(output_dir / "best_lstm.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    test = _evaluate_streaming(model, test_shards, cache_dir, dataset_config, config, device, weights)
    result = {
        "device": torch.cuda.get_device_name(0),
        "dataset_config": asdict(dataset_config),
        "train_config": asdict(config),
        "split_sizes": split_sizes,
        "class_weights": weights.cpu().tolist(),
        "history": history,
        "test": test,
    }
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def train(
    data_dir: Path,
    output_dir: Path,
    cache_dir: Path,
    dataset_config: DatasetConfig,
    config: TrainConfig,
) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this training pipeline")
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    shards = discover_shards(data_dir)
    splits = {shard.split for shard in shards}
    if {"train", "validation", "test"}.issubset(splits):
        return _train_streaming(shards, output_dir, cache_dir, dataset_config, config)

    # A single partial shard is useful for an end-to-end smoke test.
    device = torch.device("cuda")
    groups = prepare_shards(data_dir, cache_dir, dataset_config)
    train_ds = _concat(groups["train"])
    val_ds = _concat(groups["validation"])
    test_ds = _concat(groups["test"])
    loader_args = dict(
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=True,
        persistent_workers=config.num_workers > 0,
    )
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_args)
    sample = train_ds[0]
    model = EventStateLSTM(
        event_dim=sample[0].shape[-1],
        state_dim=sample[2].shape[-1],
        hidden=config.hidden,
        layers=config.layers,
        dropout=config.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scaler = torch.amp.GradScaler("cuda")
    weights = _class_weights(groups["train"]).to(device)
    output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_loss = float("inf")

    for epoch in range(config.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        seen = 0
        for batch_idx, (events, lengths, states, labels) in enumerate(train_loader):
            if config.max_batches is not None and batch_idx >= config.max_batches:
                break
            events = events.to(device, non_blocking=True)
            states = states.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(events, lengths, states)
                loss = _loss(logits, labels, weights) / config.grad_accum
            scaler.scale(loss).backward()
            if (batch_idx + 1) % config.grad_accum == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            running += float(loss.detach()) * config.grad_accum * len(labels)
            seen += len(labels)
        val = evaluate(model, val_loader, device, weights, config.max_batches)
        row = {"epoch": epoch + 1, "train_loss": running / max(seen, 1), "validation": val}
        history.append(row)
        print(json.dumps(row))
        if val["loss"] < best_loss:
            best_loss = val["loss"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "dataset_config": asdict(dataset_config),
                    "train_config": asdict(config),
                    "event_dim": sample[0].shape[-1],
                    "state_dim": sample[2].shape[-1],
                    "horizons": HORIZONS,
                },
                output_dir / "best_lstm.pt",
            )

    checkpoint = torch.load(output_dir / "best_lstm.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    test = evaluate(model, test_loader, device, weights, config.max_batches)
    result = {
        "device": torch.cuda.get_device_name(0),
        "dataset_config": asdict(dataset_config),
        "train_config": asdict(config),
        "split_sizes": {"train": len(train_ds), "validation": len(val_ds), "test": len(test_ds)},
        "class_weights": weights.cpu().tolist(),
        "history": history,
        "test": test,
    }
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
