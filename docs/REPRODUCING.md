# Reproducing the research

## Environment

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .
cargo build --release --manifest-path rust\gc-mbo\Cargo.toml
```

Python 3.12 is the reference version. GPU workflows require a compatible NVIDIA/PyTorch/XGBoost/LightGBM environment; CPU-only analysis and tests remain possible.

## Tests

```powershell
$env:PYTHONPATH='src;scripts'
.\.venv\Scripts\python.exe -m pytest
cargo test --manifest-path rust\gc-mbo\Cargo.toml
```

## Private inputs

Place licensed data outside version control under `data/` or adjust the explicit paths accepted by each script. Do not remove the data exclusions from `.gitignore`.

The codebase is an experiment archive, so entry points differ by branch. The experiment README points to its canonical scripts. High-level examples:

```powershell
$env:PYTHONPATH='src;scripts'
.\.venv\Scripts\python.exe scripts\analyze_mechanical_divergence.py
.\.venv\Scripts\python.exe scripts\analyze_information_lifetime.py
.\.venv\Scripts\python.exe scripts\train_fill_conditional_models.py
.\.venv\Scripts\python.exe scripts\train_attempt_ev_l2_v4.py
```

Use the audit/finalization script for the corresponding branch before trusting generated metrics. Exact historical outputs cannot be regenerated from this public repository alone because licensed inputs and multi-gigabyte derived matrices are intentionally absent.

