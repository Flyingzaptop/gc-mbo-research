from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/databento/MBO1007"
OUTPUT = ROOT / "artifacts/reports/databento_integrity.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    for index, item in enumerate(manifest["files"], 1):
        path = DATA / item["filename"]
        actual_hash = sha256(path) if path.exists() else None
        expected_hash = item["hash"].removeprefix("sha256:")
        row = {
            "filename": item["filename"],
            "exists": path.exists(),
            "expected_size": item["size"],
            "actual_size": path.stat().st_size if path.exists() else None,
            "expected_sha256": expected_hash,
            "actual_sha256": actual_hash,
            "matches": (
                path.exists()
                and path.stat().st_size == item["size"]
                and actual_hash == expected_hash
            ),
        }
        rows.append(row)
        print(
            f"verified={index}/{len(manifest['files'])} "
            f"file={item['filename']} matches={row['matches']}",
            flush=True,
        )
    report = {
        "source_manifest": str((DATA / "manifest.json").relative_to(ROOT)),
        "files": rows,
        "all_files_match": all(row["matches"] for row in rows),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["all_files_match"]:
        raise SystemExit("Databento integrity verification failed")


if __name__ == "__main__":
    main()
