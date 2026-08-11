from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
from sklearn.metrics import confusion_matrix, f1_score, log_loss

from gc_mbo.binary import (
    EVENT_DTYPE,
    MAGIC_EVENT,
    iter_zstd_records,
    load_cadence,
    unpack_symbol,
)
from gc_mbo.dataset import NS_SECOND, PRICE_SCALE
from gc_mbo.state_transition import build_state_series
from gc_mbo.usd_poc import (
    CACHE_VERSION,
    PHASE_D,
    PHASE_U,
    MonthCache,
    all_live_samples,
    assemble_batch,
    batch_slices,
    build_month_cache,
    load_month_cache,
    month_from_path,
    training_epoch_samples,
)
from gc_mbo.usd_tcn import DualContextTCN


ROOT = Path(__file__).resolve().parents[1]
FEATURE_ROOT = ROOT / "artifacts" / "features"
CACHE_ROOT = ROOT / "artifacts" / "cache" / "usd_poc_v1"
OUTPUT = ROOT / "artifacts" / "models" / "usd_poc_v1"
PLOT_ROOT = ROOT / "artifacts" / "plots" / "usd_poc_v1"
REPORT_PATH = ROOT / "artifacts" / "reports" / "usd_poc_v1.md"
CONFIG_PATH = ROOT / "configs" / "usd_poc_v1.json"
SEED = 42
TRAIN_BATCH = 128
EVAL_BATCH = 256
MAX_EPOCHS = 8
PATIENCE = 2
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
LATENCY_NS = 50_000_000
COMMISSION_SIDE_USD = 0.25
POSITION_OZ = 1.0
F_LAST = np.uint8(128)


def json_default(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def cadence_files() -> dict[int, Path]:
    paths = sorted(FEATURE_ROOT.glob("*.cadence.bin.zst"))
    result = {month_from_path(path): path for path in paths}
    required = set(range(202510, 202513)) | set(range(202601, 202608))
    missing = required - result.keys()
    if missing:
        raise FileNotFoundError(f"missing cadence months: {sorted(missing)}")
    return result


def events_path(cadence_path: Path) -> Path:
    path = Path(str(cadence_path).replace(".cadence.bin.zst", ".events.bin.zst"))
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = True
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = True


def build_caches(files: dict[int, Path], force: bool = False) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for month, path in files.items():
        started = time.time()
        print(json.dumps({"stage": "cache", "month": month}), flush=True)
        result[month] = build_month_cache(path, CACHE_ROOT, force=force)
        manifest = json.loads((result[month] / "manifest.json").read_text())
        print(
            json.dumps(
                {
                    "stage": "cache_done",
                    "month": month,
                    "episodes": manifest["episodes"],
                    "live_seconds": manifest["live_seconds"],
                    "elapsed_seconds": round(time.time() - started, 2),
                }
            ),
            flush=True,
        )
    return result


def ensure_compatible(caches: list[MonthCache]) -> None:
    first = caches[0]
    for cache in caches[1:]:
        if cache.feature_names != first.feature_names:
            raise RuntimeError(f"base feature mismatch in {cache.month}")
        if cache.episode_feature_names != first.episode_feature_names:
            raise RuntimeError(f"episode feature mismatch in {cache.month}")


def predict(
    model: DualContextTCN,
    caches: list[MonthCache],
    month_indices: np.ndarray,
    episode_indices: np.ndarray,
    decision_indices: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = EVAL_BATCH,
) -> tuple[np.ndarray, np.ndarray]:
    probabilities = np.empty((len(month_indices), 3), dtype=np.float32)
    targets = np.empty(len(month_indices), dtype=np.int64)
    model.eval()
    with torch.inference_mode():
        for number, selection in enumerate(batch_slices(len(month_indices), batch_size)):
            pre, live, target = assemble_batch(
                caches,
                month_indices[selection],
                episode_indices[selection],
                decision_indices[selection],
            )
            pre_tensor = torch.from_numpy(pre).to(device)
            live_tensor = torch.from_numpy(live).to(device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                logits = model(pre_tensor, live_tensor)
            probabilities[selection] = torch.softmax(logits.float(), dim=1).cpu().numpy()
            targets[selection] = target
            if number and number % 500 == 0:
                print(
                    json.dumps(
                        {
                            "stage": "inference",
                            "batches": number,
                            "rows": int(selection.stop),
                            "total": len(month_indices),
                        }
                    ),
                    flush=True,
                )
    return probabilities, targets


def full_episode_batches(
    cache: MonthCache,
    *,
    max_tokens: int = 32_768,
    max_episodes: int = 256,
):
    # The live tape is left-padded exactly like assemble_batch. These virtual
    # steps must be processed because convolution biases create non-zero hidden
    # states even on an all-zero prefix.
    lengths = cache.episodes.end - cache.episodes.raw_start + 299
    order = np.argsort(lengths, kind="stable")
    start = 0
    while start < len(order):
        end = start
        maximum = 0
        while end < len(order) and end - start < max_episodes:
            maximum = max(maximum, int(lengths[order[end]]))
            if end > start and maximum * (end - start + 1) > max_tokens:
                break
            end += 1
        if end == start:
            end += 1
        yield order[start:end]
        start = end


def predict_full_episodes(
    model: DualContextTCN,
    cache: MonthCache,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact, vectorized equivalent of per-second 300s sliding-window inference."""
    offsets = episode_offsets(cache)
    probabilities = np.empty((int(offsets[-1]), 3), dtype=np.float32)
    targets = np.empty(int(offsets[-1]), dtype=np.int64)
    base_dim = cache.features.shape[1]
    state_dim = cache.state_dim
    pre_offsets = np.arange(300, 0, -1, dtype=np.int64)
    model.eval()
    completed = 0
    with torch.inference_mode():
        for batch_number, episodes in enumerate(full_episode_batches(cache)):
            starts = cache.episodes.raw_start[episodes]
            ends = cache.episodes.end[episodes]
            orientations = cache.episodes.orientation[episodes].astype(np.float32)
            lengths = ends - starts
            maximum = int(np.max(lengths)) + 299

            pre_rows = starts[:, None] - pre_offsets[None, :]
            pre = np.zeros((len(episodes), 300, state_dim), dtype=np.float32)
            pre_base = np.asarray(cache.features[pre_rows], dtype=np.float32)
            pre_base[:, :, cache.directional_indices] *= orientations[:, None, None]
            pre[:, :, :base_dim] = pre_base

            live = np.zeros((len(episodes), maximum, state_dim), dtype=np.float32)
            for local, episode in enumerate(episodes):
                left, right = int(starts[local]), int(ends[local])
                base = np.asarray(cache.features[left:right], dtype=np.float32)
                extra = np.asarray(cache.episode_features[left:right], dtype=np.float32)
                base[:, cache.directional_indices] *= orientations[local]
                extra[:, cache.episode_directional_indices] *= orientations[local]
                live[local, 299 : 299 + right - left, :base_dim] = base
                live[local, 299 : 299 + right - left, base_dim:] = extra

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                pre_encoded = model.pre_encoder(torch.from_numpy(pre).to(device))
                live_encoded = model.episode_encoder.encode_sequence(
                    torch.from_numpy(live).to(device)
                )
                head_inputs = []
                destinations: list[slice] = []
                for local, episode in enumerate(episodes):
                    relative_confirm = int(
                        299 + cache.episodes.confirm[episode] - starts[local]
                    )
                    relative_end = int(299 + lengths[local])
                    episode_state = live_encoded[
                        local, :, relative_confirm:relative_end
                    ].transpose(0, 1)
                    context_state = pre_encoded[local].expand(len(episode_state), -1)
                    head_inputs.append(torch.cat([context_state, episode_state], dim=1))
                    destination = slice(int(offsets[episode]), int(offsets[episode + 1]))
                    destinations.append(destination)
                    targets[destination] = np.asarray(
                        cache.labels[
                            cache.episodes.confirm[episode] : cache.episodes.end[episode]
                        ],
                        dtype=np.int64,
                    )
                logits = model.head(torch.cat(head_inputs, dim=0))
                batch_probabilities = torch.softmax(logits.float(), dim=1).cpu().numpy()
            cursor = 0
            for destination in destinations:
                size = destination.stop - destination.start
                probabilities[destination] = batch_probabilities[cursor : cursor + size]
                cursor += size
            completed += len(episodes)
            if batch_number and batch_number % 100 == 0:
                print(
                    json.dumps(
                        {
                            "stage": "full_episode_inference",
                            "month": cache.month,
                            "episodes": completed,
                            "total_episodes": len(cache.episodes),
                        }
                    ),
                    flush=True,
                )
    return probabilities, targets


def boundary_statistics(
    truth: np.ndarray,
    predicted: np.ndarray,
    *,
    tolerance_seconds: int = 5,
) -> dict:
    present = predicted >= 0
    error = predicted[present] - truth[present]
    correct = present & (np.abs(predicted - truth) <= tolerance_seconds)
    tp = int(np.sum(correct))
    fp = int(np.sum(present & ~correct))
    fn = int(np.sum(~present) + np.sum(present & ~correct))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "episodes": len(truth),
        "predicted": int(np.sum(present)),
        "tp_within_5s": tp,
        "precision_within_5s": precision,
        "recall_within_5s": recall,
        "f1_within_5s": f1,
        "mae_seconds_predicted": float(np.mean(np.abs(error))) if len(error) else None,
        "median_signed_error_seconds": float(np.median(error)) if len(error) else None,
        "p90_absolute_error_seconds": float(np.quantile(np.abs(error), 0.9)) if len(error) else None,
        "premature_over_5s": int(np.sum(present & (predicted < truth - tolerance_seconds))),
        "late_over_5s": int(np.sum(present & (predicted > truth + tolerance_seconds))),
        "missed": int(np.sum(~present)),
    }


def expected_calibration_error(
    targets: np.ndarray,
    probabilities: np.ndarray,
    bins: int = 15,
) -> float:
    confidence = np.max(probabilities, axis=1)
    correct = np.argmax(probabilities, axis=1) == targets
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = 0.0
    for left, right in zip(edges[:-1], edges[1:]):
        mask = (confidence > left) & (confidence <= right)
        if np.any(mask):
            result += float(mask.mean()) * abs(
                float(correct[mask].mean()) - float(confidence[mask].mean())
            )
    return result


def episode_offsets(cache: MonthCache) -> np.ndarray:
    lengths = cache.episodes.end - cache.episodes.confirm
    return np.r_[0, np.cumsum(lengths, dtype=np.int64)]


def model_boundaries(cache: MonthCache, probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    offsets = episode_offsets(cache)
    phase = np.argmax(probabilities, axis=1)
    predicted_u = np.full(len(cache.episodes), -1, dtype=np.int64)
    predicted_d = np.full(len(cache.episodes), -1, dtype=np.int64)
    for episode in range(len(cache.episodes)):
        left, right = int(offsets[episode]), int(offsets[episode + 1])
        not_u = np.flatnonzero(phase[left:right] != PHASE_U)
        if len(not_u):
            predicted_u[episode] = int(cache.episodes.confirm[episode] + not_u[0])
        is_d = np.flatnonzero(phase[left:right] == PHASE_D)
        if len(is_d):
            predicted_d[episode] = int(cache.episodes.confirm[episode] + is_d[0])
    return predicted_u, predicted_d


def evaluate_probabilities(
    cache: MonthCache,
    probabilities: np.ndarray,
    targets: np.ndarray,
) -> tuple[dict, np.ndarray, np.ndarray]:
    predicted_phase = np.argmax(probabilities, axis=1)
    one_hot = np.eye(3, dtype=np.float64)[targets]
    predicted_u, predicted_d = model_boundaries(cache, probabilities)
    truth_u = np.maximum(cache.episodes.peak, cache.episodes.confirm)
    truth_d = np.where(
        cache.episodes.d_start >= 0,
        np.maximum(cache.episodes.d_start, cache.episodes.confirm),
        -1,
    )
    d_exists = truth_d >= 0
    metrics = {
        "month": cache.month,
        "seconds": len(targets),
        "episodes": len(cache.episodes),
        "phase_distribution": {
            name: int(np.sum(targets == index))
            for index, name in enumerate(("U", "S", "D"))
        },
        "macro_f1": float(f1_score(targets, predicted_phase, average="macro")),
        "log_loss": float(log_loss(targets, probabilities, labels=[0, 1, 2])),
        "multiclass_brier": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        "ece_15_bins": expected_calibration_error(targets, probabilities),
        "confusion_matrix_true_rows_pred_columns": confusion_matrix(
            targets, predicted_phase, labels=[0, 1, 2]
        ).tolist(),
        "u_end": boundary_statistics(truth_u, predicted_u),
        "s_to_d": boundary_statistics(truth_d[d_exists], predicted_d[d_exists])
        if np.any(d_exists)
        else None,
        "episodes_without_factual_d": int(np.sum(~d_exists)),
    }
    return metrics, predicted_u, predicted_d


def median_time_baseline(train_caches: list[MonthCache], cache: MonthCache) -> tuple[int, np.ndarray, dict]:
    offsets = np.concatenate(
        [
            np.maximum(item.episodes.peak, item.episodes.confirm) - item.episodes.confirm
            for item in train_caches
        ]
    )
    median = int(np.rint(np.median(offsets)))
    prediction = np.minimum(cache.episodes.confirm + median, cache.episodes.end - 1)
    truth = np.maximum(cache.episodes.peak, cache.episodes.confirm)
    return median, prediction, boundary_statistics(truth, prediction)


def retracement_baseline(cache: MonthCache, fraction: float = 0.20) -> tuple[np.ndarray, dict]:
    names = cache.episode_feature_names
    peak_column = names.index("running_peak_gap_ticks")
    retrace_column = names.index("retrace_from_running_peak_ticks")
    prediction = np.full(len(cache.episodes), -1, dtype=np.int64)
    for episode, (left, right) in enumerate(zip(cache.episodes.confirm, cache.episodes.end)):
        values = np.asarray(cache.episode_features[left:right], dtype=np.float32)
        crossed = np.flatnonzero(
            values[:, retrace_column] >= fraction * values[:, peak_column]
        )
        if len(crossed):
            prediction[episode] = int(left + crossed[0])
    truth = np.maximum(cache.episodes.peak, cache.episodes.confirm)
    return prediction, boundary_statistics(truth, prediction)


def train_model(
    train_caches: list[MonthCache],
    validation_cache: MonthCache,
    device: torch.device,
) -> tuple[DualContextTCN, list[dict], dict, np.ndarray, np.ndarray, np.ndarray]:
    state_dim = train_caches[0].state_dim
    model = DualContextTCN(
        state_dim,
        channels=64,
        kernel_size=3,
        dropout=0.1,
        fusion_hidden=128,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    history: list[dict] = []
    best_score = (-math.inf, -math.inf)
    best_state = None
    best_payload: tuple[dict, np.ndarray, np.ndarray, np.ndarray] | None = None
    stale = 0
    for epoch in range(MAX_EPOCHS):
        started = time.time()
        month_idx, episode_idx, decision_idx, weights = training_epoch_samples(
            train_caches, seed=SEED, epoch=epoch
        )
        model.train()
        running_loss = 0.0
        running_weight = 0.0
        for batch_number, selection in enumerate(batch_slices(len(month_idx), TRAIN_BATCH)):
            pre, live, target = assemble_batch(
                train_caches,
                month_idx[selection],
                episode_idx[selection],
                decision_idx[selection],
            )
            pre_tensor = torch.from_numpy(pre).to(device)
            live_tensor = torch.from_numpy(live).to(device)
            target_tensor = torch.from_numpy(target).to(device)
            weight_tensor = torch.from_numpy(weights[selection]).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                logits = model(pre_tensor, live_tensor)
                losses = torch.nn.functional.cross_entropy(
                    logits, target_tensor, reduction="none"
                )
                loss = torch.sum(losses * weight_tensor) / torch.sum(weight_tensor)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(torch.sum(losses.detach() * weight_tensor).cpu())
            running_weight += float(torch.sum(weight_tensor).cpu())
            if batch_number and batch_number % 200 == 0:
                print(
                    json.dumps(
                        {
                            "stage": "train",
                            "epoch": epoch + 1,
                            "batch": batch_number,
                            "batches": math.ceil(len(month_idx) / TRAIN_BATCH),
                            "loss": running_loss / max(running_weight, 1e-12),
                        }
                    ),
                    flush=True,
                )

        probabilities, targets = predict_full_episodes(
            model, validation_cache, device
        )
        metrics, predicted_u, _ = evaluate_probabilities(
            validation_cache, probabilities, targets
        )
        row = {
            "epoch": epoch + 1,
            "train_loss": running_loss / max(running_weight, 1e-12),
            "validation": metrics,
            "elapsed_seconds": time.time() - started,
        }
        history.append(row)
        score = (metrics["u_end"]["f1_within_5s"], metrics["macro_f1"])
        print(json.dumps(row, default=json_default), flush=True)
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_payload = (metrics, probabilities, targets, predicted_u)
            stale = 0
            checkpoint = {
                "state_dict": best_state,
                "state_dim": state_dim,
                "feature_names": list(train_caches[0].feature_names),
                "episode_feature_names": list(train_caches[0].episode_feature_names),
                "epoch": epoch + 1,
                "validation_metrics": metrics,
                "configuration": json.loads(CONFIG_PATH.read_text(encoding="utf-8")),
            }
            torch.save(checkpoint, OUTPUT / "model.pt")
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    if best_state is None or best_payload is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)
    return model, history, best_payload[0], best_payload[1], best_payload[2], best_payload[3]


def write_predictions(
    cache: MonthCache,
    cadence_path: Path,
    probabilities: np.ndarray,
    targets: np.ndarray,
    output: Path,
) -> None:
    _, episode_index, decision_index = all_live_samples([cache])
    rows = load_cadence(cadence_path)
    frame = pl.DataFrame(
        {
            "month": np.full(len(decision_index), cache.month, dtype=np.int32),
            "episode_id": cache.episodes.episode_id[episode_index],
            "row_index": decision_index,
            "ts": rows["ts"][decision_index].astype(np.int64),
            "target_phase": targets.astype(np.int8),
            "predicted_phase": np.argmax(probabilities, axis=1).astype(np.int8),
            "pU": probabilities[:, 0],
            "pS": probabilities[:, 1],
            "pD": probabilities[:, 2],
        }
    ).with_columns(
        pl.from_epoch("ts", time_unit="ns").dt.replace_time_zone("UTC").alias("time_utc")
    )
    frame.write_parquet(output, compression="zstd", statistics=True)


def match_flast_quotes(
    event_path: Path,
    target_ts: np.ndarray,
    target_symbol: np.ndarray,
) -> dict[str, np.ndarray]:
    quote_ts = np.full(len(target_ts), -1, dtype=np.int64)
    bid = np.full(len(target_ts), np.nan, dtype=np.float64)
    ask = np.full(len(target_ts), np.nan, dtype=np.float64)
    groups: dict[int, dict[str, object]] = {}
    for raw_symbol in np.unique(target_symbol):
        symbol = int(raw_symbol)
        members = np.flatnonzero(target_symbol == raw_symbol)
        order = members[np.argsort(target_ts[members], kind="stable")]
        groups[symbol] = {"order": order, "pointer": 0}
    for chunk_number, chunk in enumerate(
        iter_zstd_records(event_path, EVENT_DTYPE, MAGIC_EVENT, rows_per_chunk=1_000_000)
    ):
        mask = (
            ((chunk["flags"] & F_LAST) != 0)
            & (chunk["is_snapshot"] == 0)
            & (chunk["book_valid"] == 1)
            & (chunk["bid_px"] > 0)
            & (chunk["ask_px"] > chunk["bid_px"])
        )
        selected = chunk[mask]
        if not len(selected):
            continue
        for raw_symbol in np.unique(selected["symbol"]):
            symbol = int(raw_symbol)
            if symbol not in groups:
                continue
            events = selected[selected["symbol"] == raw_symbol]
            event_time = events["effective_ts"].astype(np.int64)
            if np.any(event_time[1:] < event_time[:-1]):
                events = events[np.argsort(event_time, kind="stable")]
                event_time = events["effective_ts"].astype(np.int64)
            state = groups[symbol]
            order = state["order"]
            pointer = int(state["pointer"])
            remaining = order[pointer:]
            count = int(np.searchsorted(target_ts[remaining], event_time[-1], side="right"))
            if not count:
                continue
            targets = remaining[:count]
            locations = np.searchsorted(event_time, target_ts[targets], side="left")
            valid = locations < len(events)
            targets = targets[valid]
            locations = locations[valid]
            quote_ts[targets] = event_time[locations]
            bid[targets] = events["bid_px"][locations].astype(np.float64) / PRICE_SCALE
            ask[targets] = events["ask_px"][locations].astype(np.float64) / PRICE_SCALE
            state["pointer"] = pointer + count
        if chunk_number and chunk_number % 250 == 0:
            found = int(np.sum(quote_ts >= 0))
            print(
                json.dumps(
                    {
                        "stage": "execution_quotes",
                        "file": event_path.name,
                        "chunks": chunk_number,
                        "matched": found,
                        "targets": len(target_ts),
                    }
                ),
                flush=True,
            )
        if all(int(state["pointer"]) >= len(state["order"]) for state in groups.values()):
            break
    return {"quote_ts": quote_ts, "bid": bid, "ask": ask}


def trading_diagnostic(
    split: str,
    cache: MonthCache,
    cadence_path: Path,
    predicted_u: np.ndarray,
) -> tuple[pl.DataFrame, dict]:
    rows = load_cadence(cadence_path)
    selected_episode = np.flatnonzero(predicted_u >= 0)
    entry_row = predicted_u[selected_episode]
    exit_row = cache.episodes.end[selected_episode]
    symbols = cache.episodes.symbol[selected_episode]
    entry_target = rows["ts"][entry_row].astype(np.int64) + LATENCY_NS
    exit_target = rows["ts"][exit_row].astype(np.int64) + LATENCY_NS
    target_ts = np.concatenate([entry_target, exit_target])
    target_symbols = np.concatenate([symbols, symbols])
    quotes = match_flast_quotes(events_path(cadence_path), target_ts, target_symbols)
    count = len(selected_episode)
    entry_quote_ts = quotes["quote_ts"][:count]
    exit_quote_ts = quotes["quote_ts"][count:]
    entry_bid, exit_bid = quotes["bid"][:count], quotes["bid"][count:]
    entry_ask, exit_ask = quotes["ask"][:count], quotes["ask"][count:]
    orientation = cache.episodes.orientation[selected_episode].astype(np.int8)
    direction = -orientation
    entry_px = np.where(direction > 0, entry_ask, entry_bid)
    exit_px = np.where(direction > 0, exit_bid, exit_ask)
    valid = (
        (entry_quote_ts >= 0)
        & (exit_quote_ts >= 0)
        & np.isfinite(entry_px)
        & np.isfinite(exit_px)
    )
    gross = direction.astype(np.float64) * (exit_px - entry_px) * POSITION_OZ
    net = gross - 2 * COMMISSION_SIDE_USD
    frame = pl.DataFrame(
        {
            "split": np.full(count, split),
            "month": np.full(count, cache.month, dtype=np.int32),
            "episode_id": cache.episodes.episode_id[selected_episode],
            "symbol": [unpack_symbol(int(value)) for value in symbols],
            "orientation": orientation,
            "direction": direction,
            "decision_row": entry_row,
            "raw_cross_exit_row": exit_row,
            "decision_ts": rows["ts"][entry_row].astype(np.int64),
            "raw_cross_exit_ts": rows["ts"][exit_row].astype(np.int64),
            "entry_quote_ts": entry_quote_ts,
            "exit_quote_ts": exit_quote_ts,
            "entry_bid": entry_bid,
            "entry_ask": entry_ask,
            "exit_bid": exit_bid,
            "exit_ask": exit_ask,
            "entry_px": entry_px,
            "exit_px": exit_px,
            "spread_entry_usd": entry_ask - entry_bid,
            "spread_exit_usd": exit_ask - exit_bid,
            "gross_pnl_usd": gross,
            "commission_usd": np.full(count, 2 * COMMISSION_SIDE_USD),
            "net_pnl_usd": net,
            "quote_valid": valid,
        }
    ).filter(pl.col("quote_valid"))
    metrics = pnl_metrics(frame, requested=count, missing=count - frame.height)
    return frame, metrics


def pnl_metrics(frame: pl.DataFrame, *, requested: int, missing: int) -> dict:
    if frame.is_empty():
        return {
            "requested_trades": requested,
            "trades": 0,
            "missing_quotes": missing,
            "net_pnl_usd": 0.0,
        }
    pnl = frame["net_pnl_usd"].to_numpy()
    equity = 1000.0 + np.cumsum(pnl)
    peak = np.maximum.accumulate(np.r_[1000.0, equity])
    curve = np.r_[1000.0, equity]
    drawdown = peak - curve
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    return {
        "requested_trades": requested,
        "trades": len(pnl),
        "missing_quotes": missing,
        "wins": int(np.sum(pnl > 0)),
        "win_rate_pct": float(100 * np.mean(pnl > 0)),
        "net_pnl_usd": float(np.sum(pnl)),
        "mean_pnl_usd": float(np.mean(pnl)),
        "median_pnl_usd": float(np.median(pnl)),
        "profit_factor": float(np.sum(wins) / max(-np.sum(losses), 1e-12)),
        "max_drawdown_usd": float(np.max(drawdown)),
        "final_bank_usd": float(equity[-1]),
        "average_entry_spread_usd": float(frame["spread_entry_usd"].mean()),
        "average_exit_spread_usd": float(frame["spread_exit_usd"].mean()),
    }


def plot_episode_examples(
    split: str,
    cache: MonthCache,
    cadence_path: Path,
    probabilities: np.ndarray,
    predicted_u: np.ndarray,
    count: int = 10,
) -> list[str]:
    rows = load_cadence(cadence_path)
    series = build_state_series(rows)
    offsets = episode_offsets(cache)
    candidates = np.flatnonzero(predicted_u >= 0)
    if not len(candidates):
        candidates = np.arange(len(cache.episodes))
    chosen = candidates[
        np.unique(np.rint(np.linspace(0, len(candidates) - 1, min(count, len(candidates)))).astype(int))
    ]
    outputs: list[str] = []
    phase_names = ("U", "S", "D")
    colors = ("#2869b2", "#d99119", "#c9364f")
    for number, episode in enumerate(chosen, 1):
        raw_start = int(cache.episodes.raw_start[episode])
        confirm = int(cache.episodes.confirm[episode])
        end = int(cache.episodes.end[episode])
        peak = int(cache.episodes.peak[episode])
        d_start = int(cache.episodes.d_start[episode])
        predicted = int(predicted_u[episode])
        left = max(raw_start - 60, 0)
        right = min(end + 20, len(rows))
        times = rows["ts"][left:right].astype("datetime64[ns]")
        probability_left = int(offsets[episode])
        probability_right = int(offsets[episode + 1])
        probability_times = rows["ts"][confirm:end].astype("datetime64[ns]")
        fig, (price_axis, probability_axis) = plt.subplots(
            2,
            1,
            figsize=(15, 8),
            sharex=True,
            gridspec_kw={"height_ratios": [2.2, 1.0]},
            constrained_layout=True,
        )
        price_axis.plot(times, series.mid[left:right], label="Mid", color="#222222", linewidth=1.0)
        price_axis.plot(
            times,
            series.lines.vwap_5m[left:right],
            label="VWAP 5m",
            color="#7a3db8",
            linewidth=1.3,
        )
        price_axis.axvline(np.datetime64(int(rows["ts"][confirm]), "ns"), color="#666666", linestyle=":", label="confirmed")
        price_axis.axvline(np.datetime64(int(rows["ts"][peak]), "ns"), color="#16864b", linestyle="--", label="true end-U")
        if predicted >= 0:
            price_axis.axvline(np.datetime64(int(rows["ts"][predicted]), "ns"), color="#d12e2e", linestyle="--", label="pred end-U")
        if d_start >= 0:
            price_axis.axvline(np.datetime64(int(rows["ts"][d_start]), "ns"), color="#d99119", linestyle=":", label="true D")
        price_axis.axvline(np.datetime64(int(rows["ts"][end]), "ns"), color="#111111", linestyle="-.", label="exit cross")
        price_axis.set_ylabel("GC price (USD/oz)")
        price_axis.grid(alpha=0.2)
        price_axis.legend(loc="best", ncol=3)
        error = predicted - max(peak, confirm) if predicted >= 0 else None
        price_axis.set_title(
            f"{split.upper()} #{number:02d} | episode {int(cache.episodes.episode_id[episode])} | "
            f"end-U error {error if error is not None else 'MISS'}s"
        )
        episode_probabilities = probabilities[probability_left:probability_right]
        for index, (name, color) in enumerate(zip(phase_names, colors)):
            probability_axis.plot(
                probability_times,
                episode_probabilities[:, index],
                label=f"p{name}",
                color=color,
                linewidth=1.0,
            )
        probability_axis.set_ylim(0.0, 1.02)
        probability_axis.set_ylabel("probability")
        probability_axis.set_xlabel("Time (UTC)")
        probability_axis.grid(alpha=0.2)
        probability_axis.legend(loc="best", ncol=3)
        probability_axis.xaxis.set_major_formatter(
            mdates.DateFormatter("%Y-%m-%d\n%H:%M:%S", tz=mdates.UTC)
        )
        output = PLOT_ROOT / f"{split}_episode_{number:02d}.png"
        fig.savefig(output, dpi=150)
        plt.close(fig)
        outputs.append(str(output))
    return outputs


def plot_equity(ledger: pl.DataFrame) -> Path:
    ordered = ledger.sort("entry_quote_ts")
    pnl = ordered["net_pnl_usd"].to_numpy() if ordered.height else np.empty(0)
    equity = np.r_[1000.0, 1000.0 + np.cumsum(pnl)]
    fig, axis = plt.subplots(figsize=(13, 5), constrained_layout=True)
    axis.plot(np.arange(len(equity)), equity, color="#2166ac", linewidth=1.2)
    axis.axhline(1000.0, color="#555555", linestyle="--", linewidth=0.8)
    axis.set_title("U/S/D PoC diagnostic equity — fixed 0.01 lot")
    axis.set_xlabel("Trade number")
    axis.set_ylabel("Bank (USD)")
    axis.grid(alpha=0.2)
    output = PLOT_ROOT / "equity.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def report_markdown(report: dict) -> str:
    def pct(value):
        return f"{100 * value:.2f}%"

    lines = [
        "# Price–VWAP U/S/D classifier — PoC v1",
        "",
        "## Итог",
        "",
        report["conclusion"],
        "",
        "Модель не отправляет реальные или demo-ордера. PnL — диагностический Databento GC BBO proxy для будущего исполнения на cTrader XAUUSD.",
        "",
        "## Структурные результаты",
        "",
        "| Split | End-U F1 ±5s | MAE, s | Macro-F1 | Log loss | ECE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split in ("validation", "test"):
        item = report[split]["model"]
        boundary = item["u_end"]
        lines.append(
            f"| {split} | {pct(boundary['f1_within_5s'])} | "
            f"{boundary['mae_seconds_predicted'] if boundary['mae_seconds_predicted'] is not None else 'n/a':} | "
            f"{item['macro_f1']:.4f} | {item['log_loss']:.4f} | {item['ece_15_bins']:.4f} |"
        )
    lines.extend(
        [
            "",
            "### End-U baselines",
            "",
            "| Split | Model F1 | Median-timer F1 | Causal 20% retracement F1 |",
            "|---|---:|---:|---:|",
        ]
    )
    for split in ("validation", "test"):
        item = report[split]
        lines.append(
            f"| {split} | {pct(item['model']['u_end']['f1_within_5s'])} | "
            f"{pct(item['median_timer']['f1_within_5s'])} | "
            f"{pct(item['retracement']['f1_within_5s'])} |"
        )
    lines.extend(
        [
            "",
            "## Trading diagnostic",
            "",
            "Исполнение: 50 ms, первая следующая valid non-snapshot `F_LAST` книга, long Ask→Bid / short Bid→Ask, реальный переменный GC spread, 1 oz, $0.25 комиссии за сторону.",
            "",
            "| Split | Trades | Win rate | Net PnL | Mean/trade | Profit factor | Max DD |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for split in ("validation", "test", "combined"):
        item = report["trading"][split]
        lines.append(
            f"| {split} | {item.get('trades', 0):,} | {item.get('win_rate_pct', 0):.2f}% | "
            f"${item.get('net_pnl_usd', 0):+.2f} | ${item.get('mean_pnl_usd', 0):+.4f} | "
            f"{item.get('profit_factor', 0):.3f} | ${item.get('max_drawdown_usd', 0):.2f} |"
        )
    lines.extend(
        [
            "",
            "## Protocol",
            "",
            f"- Cache/version: `{CACHE_VERSION}`.",
            "- Train: 2025-10…2026-05; validation: 2026-06; test: 2026-07.",
            "- Один фиксированный dual causal TCN; hyperparameter search не выполнялся.",
            "- Вход: первый `argmax(pU,pS,pD) != U`; без confidence/persistence threshold.",
            "- Mechanical VWAP: expiry-only и flat-current-Mid volume fan 0.5×/1×/2× для 5/15/30/60/75/120/150s.",
            "- U teacher использует будущее только в offline label; все model inputs causal.",
            "",
            "## Артефакты",
            "",
            "- `artifacts/models/usd_poc_v1/model.pt`",
            "- `artifacts/models/usd_poc_v1/validation_probabilities.parquet`",
            "- `artifacts/models/usd_poc_v1/test_probabilities.parquet`",
            "- `artifacts/models/usd_poc_v1/trades.parquet`",
            "- `artifacts/models/usd_poc_v1/metrics.json`",
            "- `artifacts/plots/usd_poc_v1/`",
            "",
            "## Ограничения",
            "",
            "- July уже использовался в прежних исследованиях проекта, поэтому это development test, не новый lockbox.",
            "- GC BBO не является историческим cTrader XAUUSD BBO; basis/venue latency не проверены.",
            "- Profitability не была целью early stopping; checkpoint выбран только по June end-U F1 ±5s.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-cache", action="store_true")
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    seed_everything(SEED)
    if not torch.cuda.is_available() and not args.cache_only:
        raise RuntimeError("CUDA GPU is required by the frozen PoC protocol")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    PLOT_ROOT.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    files = cadence_files()
    cache_paths = build_caches(files, force=args.force_cache)
    if args.cache_only:
        return
    caches = {month: load_month_cache(path) for month, path in cache_paths.items()}
    train_months = [202510, 202511, 202512, 202601, 202602, 202603, 202604, 202605]
    train_caches = [caches[month] for month in train_months]
    validation_cache = caches[202606]
    test_cache = caches[202607]
    ensure_compatible(train_caches + [validation_cache, test_cache])
    device = torch.device("cuda")
    model, history, validation_metrics, validation_prob, validation_targets, validation_pred_u = train_model(
        train_caches, validation_cache, device
    )
    test_prob, test_targets = predict_full_episodes(model, test_cache, device)
    test_metrics, test_pred_u, _ = evaluate_probabilities(
        test_cache, test_prob, test_targets
    )
    median_seconds, _, validation_timer = median_time_baseline(
        train_caches, validation_cache
    )
    _, _, test_timer = median_time_baseline(train_caches, test_cache)
    _, validation_retrace = retracement_baseline(validation_cache)
    _, test_retrace = retracement_baseline(test_cache)

    write_predictions(
        validation_cache,
        files[202606],
        validation_prob,
        validation_targets,
        OUTPUT / "validation_probabilities.parquet",
    )
    write_predictions(
        test_cache,
        files[202607],
        test_prob,
        test_targets,
        OUTPUT / "test_probabilities.parquet",
    )
    validation_ledger, validation_pnl = trading_diagnostic(
        "validation", validation_cache, files[202606], validation_pred_u
    )
    test_ledger, test_pnl = trading_diagnostic(
        "test", test_cache, files[202607], test_pred_u
    )
    ledger = pl.concat([validation_ledger, test_ledger], how="vertical_relaxed").sort(
        "entry_quote_ts"
    )
    ledger.write_parquet(OUTPUT / "trades.parquet", compression="zstd")
    combined_pnl = pnl_metrics(ledger, requested=ledger.height, missing=0)
    plot_equity(ledger)
    validation_plots = plot_episode_examples(
        "validation",
        validation_cache,
        files[202606],
        validation_prob,
        validation_pred_u,
    )
    test_plots = plot_episode_examples(
        "test", test_cache, files[202607], test_prob, test_pred_u
    )

    structural = (
        test_metrics["u_end"]["f1_within_5s"]
        > max(
            test_timer["f1_within_5s"],
            test_retrace["f1_within_5s"],
        )
    )
    economic = validation_pnl["net_pnl_usd"] > 0 and test_pnl["net_pnl_usd"] > 0
    if structural and economic:
        conclusion = "**SUPPORTED:** PoC превзошёл обе causal baseline по end-U и дал положительный diagnostic PnL на June и July."
    elif structural:
        conclusion = "**PARTIAL:** фазовая модель превзошла baseline по July end-U, но economic diagnostic не подтвердился одновременно на June и July."
    else:
        conclusion = "**NOT SUPPORTED:** PoC не превзошёл обе простые causal baseline по July end-U; усложнять/тюнить эту конфигурацию пока нельзя считать оправданным."
    report = {
        "experiment": "Price-VWAP U/S/D PoC v1",
        "device": torch.cuda.get_device_name(0),
        "seed": SEED,
        "configuration": json.loads(CONFIG_PATH.read_text(encoding="utf-8")),
        "cache_version": CACHE_VERSION,
        "training_history": history,
        "best_epoch": int(torch.load(OUTPUT / "model.pt", map_location="cpu")["epoch"]),
        "median_timer_seconds": median_seconds,
        "validation": {
            "model": validation_metrics,
            "median_timer": validation_timer,
            "retracement": validation_retrace,
        },
        "test": {
            "model": test_metrics,
            "median_timer": test_timer,
            "retracement": test_retrace,
        },
        "trading": {
            "validation": validation_pnl,
            "test": test_pnl,
            "combined": combined_pnl,
        },
        "plots": validation_plots + test_plots + [str(PLOT_ROOT / "equity.png")],
        "conclusion": conclusion,
    }
    (OUTPUT / "metrics.json").write_text(
        json.dumps(report, indent=2, default=json_default), encoding="utf-8"
    )
    REPORT_PATH.write_text(report_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2, default=json_default), flush=True)


if __name__ == "__main__":
    main()
