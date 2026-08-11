from __future__ import annotations

import json
import os
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/reports/credential_scan.json"
TEXT_SUFFIXES = {
    ".json",
    ".md",
    ".ps1",
    ".py",
    ".rs",
    ".toml",
    ".yaml",
    ".yml",
    ".log",
    ".txt",
}
SKIP_PARTS = {".git", ".venv", "data", "features", "cache", "target", "__pycache__"}
PATTERNS = {
    "embedded_api_credential": re.compile(
        r"(?i)(?:client[_ -]?secret|access[_ -]?token|refresh[_ -]?token)"
        r"\s*[:=]\s*['\"]?[A-Za-z0-9_-]{20,}"
    ),
    "embedded_account_id": re.compile(
        r"(?i)account[_ -]?id\s*[:=]\s*['\"]?\d{6,}"
    ),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}


def should_scan(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    if path.suffix.lower() not in TEXT_SUFFIXES:
        return False
    if any(part in SKIP_PARTS for part in relative.parts):
        return False
    return True


def main() -> None:
    findings = []
    scanned = 0
    for directory, names, files in os.walk(ROOT):
        names[:] = [name for name in names if name not in SKIP_PARTS]
        for filename in files:
            path = Path(directory) / filename
            if not should_scan(path):
                continue
            scanned += 1
            text = path.read_text(encoding="utf-8", errors="replace")
            for line_number, line in enumerate(text.splitlines(), start=1):
                for kind, pattern in PATTERNS.items():
                    if pattern.search(line):
                        findings.append(
                            {
                                "path": str(path.relative_to(ROOT)),
                                "line": line_number,
                                "kind": kind,
                            }
                        )
    report = {
        "scanned_text_files": scanned,
        "findings": findings,
        "clean": not findings,
        "note": "Credential values are never included in this report.",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if findings:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
