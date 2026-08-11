from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "artifacts/reports/artifact_manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    failures = []
    for name, expected in manifest["files"].items():
        path = ROOT / name
        if not path.is_file():
            failures.append(f"missing:{name}")
            continue
        if path.stat().st_size != expected["bytes"]:
            failures.append(f"size:{name}")
        if sha256(path) != expected["sha256"]:
            failures.append(f"sha256:{name}")

    plot_checks = {
        "trade_plot_png_count": len(
            list((ROOT / "artifacts/plots/final-policy-trades").glob("*.png"))
        ),
        "strict_60s_trade_plot_png_count": len(
            list(
                (ROOT / "artifacts/plots/strict-consensus-60s-trades").glob(
                    "*.png"
                )
            )
        ),
    }
    for name, actual in plot_checks.items():
        if actual != manifest[name]:
            failures.append(f"count:{name}")

    png_paths = {
        ROOT / name
        for name in manifest["files"]
        if name.lower().endswith(".png")
    }
    png_paths.update(
        (ROOT / "artifacts/plots/final-policy-trades").glob("*.png")
    )
    png_paths.update(
        (ROOT / "artifacts/plots/strict-consensus-60s-trades").glob("*.png")
    )
    for path in sorted(png_paths):
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception:
            failures.append(f"png:{path.relative_to(ROOT).as_posix()}")

    json_paths = [
        ROOT / name for name in manifest["files"] if name.lower().endswith(".json")
    ]
    parquet_paths = [
        ROOT / name
        for name in manifest["files"]
        if name.lower().endswith(".parquet")
    ]
    for path in json_paths:
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            failures.append(f"json:{path.relative_to(ROOT).as_posix()}")
    for path in parquet_paths:
        try:
            pl.read_parquet_schema(path)
        except Exception:
            failures.append(f"parquet:{path.relative_to(ROOT).as_posix()}")

    result = {
        "manifest_files_checked": len(manifest["files"]),
        **plot_checks,
        "png_files_decoded": len(png_paths),
        "json_files_parsed": len(json_paths),
        "parquet_schemas_read": len(parquet_paths),
        "failures": failures,
        "verified": not failures,
    }
    print(json.dumps(result, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
