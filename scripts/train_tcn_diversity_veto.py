from __future__ import annotations

from pathlib import Path

import train_gru_diversity_veto as base
from gc_mbo.context_tcn import ContextTCN


ROOT = Path(__file__).resolve().parents[1]
base.ContextGRU = ContextTCN
base.OUTPUT = ROOT / "artifacts/models/tcn_diversity_veto_v1"
base.SEED = 807
base.ARCHITECTURE_DESCRIPTION = (
    "ContextTCN, seed 807, six causal dilated-convolution blocks, "
    "same causal inputs and 120s target"
)


if __name__ == "__main__":
    base.main()
