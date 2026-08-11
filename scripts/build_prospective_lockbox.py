from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/reports/prospective_lockbox.json"
CONFIGS = (
    "configs/demo_policy_v2_8seed.json",
    "configs/demo_policy_v3_wait120.json",
    "configs/prospective_shadow_protocol.json",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> None:
    files = list(CONFIGS)
    for config_name in CONFIGS[:2]:
        config = json.loads((ROOT / config_name).read_text(encoding="utf-8"))
        files.append(config["xgboost"]["model_path"])
        files.extend(model["model_path"] for model in config["context_lstm"])
    files = sorted(set(files))
    frozen_at_utc = os.environ.get("LOCKBOX_FROZEN_AT_UTC") or datetime.now(
        timezone.utc
    ).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    report = {
        "status": "frozen_for_next_unseen_shadow_period",
        "frozen_at_utc": frozen_at_utc,
        "broker_orders_allowed": False,
        "files": {
            name: {
                "bytes": (ROOT / name).stat().st_size,
                "sha256": sha256(ROOT / name),
            }
            for name in files
        },
        "rule": (
            "Any hash change invalidates prospective status and requires a new lock-box "
            "period beginning after the change."
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
