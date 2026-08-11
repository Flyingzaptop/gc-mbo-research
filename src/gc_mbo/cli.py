from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from .dataset import DatasetConfig
from .train_lstm import TrainConfig, train


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gc-mbo")
    sub = parser.add_subparsers(dest="command", required=True)

    extract = sub.add_parser("extract")
    extract.add_argument("--data-dir", type=Path, default=Path("data/databento/MBO1007"))
    extract.add_argument("--output-dir", type=Path, default=Path("artifacts/features"))
    extract.add_argument("--max-input-records", type=int)

    lstm = sub.add_parser("train-lstm")
    lstm.add_argument("--data-dir", type=Path, default=Path("artifacts/features"))
    lstm.add_argument("--cache-dir", type=Path, default=Path("artifacts/cache"))
    lstm.add_argument("--output-dir", type=Path, default=Path("artifacts/models/lstm"))
    lstm.add_argument("--epochs", type=int, default=5)
    lstm.add_argument("--batch-size", type=int, default=64)
    lstm.add_argument("--learning-rate", type=float, default=2e-4)
    lstm.add_argument("--weight-decay", type=float, default=1e-4)
    lstm.add_argument("--hidden", type=int, default=64)
    lstm.add_argument("--layers", type=int, default=2)
    lstm.add_argument("--dropout", type=float, default=0.15)
    lstm.add_argument("--grad-accum", type=int, default=4)
    lstm.add_argument("--max-events", type=int, default=2048)
    lstm.add_argument("--context-seconds", type=int, default=120)
    lstm.add_argument("--sample-every", type=int, default=5)
    lstm.add_argument("--max-samples", type=int)
    lstm.add_argument("--max-batches", type=int)
    lstm.add_argument("--num-workers", type=int, default=0)
    lstm.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "extract":
        root = Path(__file__).resolve().parents[2]
        rust_dir = root / "rust" / "gc-mbo"
        exe = rust_dir / "target" / "release" / "gc-mbo.exe"
        if not exe.exists():
            subprocess.run(["cargo", "build", "--release"], cwd=rust_dir, check=True)
        inputs = sorted(args.data_dir.glob("*.mbo.dbn.zst"))
        command = [str(exe), "extract", *map(str, inputs), "--output-dir", str(args.output_dir)]
        if args.max_input_records:
            command += ["--max-input-records", str(args.max_input_records)]
        subprocess.run(command, check=True)
    elif args.command == "train-lstm":
        result = train(
            args.data_dir,
            args.output_dir,
            args.cache_dir,
            DatasetConfig(
                max_events=args.max_events,
                context_seconds=args.context_seconds,
                sample_every=args.sample_every,
                max_samples=args.max_samples,
            ),
            TrainConfig(
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                hidden=args.hidden,
                layers=args.layers,
                dropout=args.dropout,
                grad_accum=args.grad_accum,
                max_batches=args.max_batches,
                num_workers=args.num_workers,
                seed=args.seed,
            ),
        )
        print(result["test"])


if __name__ == "__main__":
    main()
