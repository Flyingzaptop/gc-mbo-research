from __future__ import annotations

import json

from walk_forward_consensus import run_fold


if __name__ == "__main__":
    print(json.dumps(run_fold(202605, 202606, 202607), indent=2))
