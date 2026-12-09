# Solvendo Internship 2026 — Problem A (The Reconciler) Setup & Execution

## Requirements

- **OS**: Linux (tested on x86_64 Linux)
- **Python**: Python 3.9+ (tested on Python 3.11.2)
- **Dependencies**: Only `numpy` and `pandas` (zero internet access, zero GPU, zero XGBoost/RapidFuzz/scikit-learn/external database dependencies).

## Installation

### Standard installation (if installing in a fresh virtual environment)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Fully offline installation (air-gapped Linux machine)
If pre-downloading wheels on a machine with internet access before transferring to an offline Linux machine:
```bash
pip download -r requirements.txt -d wheels/
# On the offline Linux machine:
pip install --no-index --find-links=wheels/ -r requirements.txt
```

## Running Inference (Evaluation Command)

Make sure `run.sh` is executable:
```bash
chmod +x run.sh
```

Run the reconciler on any pair of registry CSV files (does **not** require `sample_key.csv` or internet access):
```bash
./run.sh register_a.csv register_b.csv matches.csv
```

To explicitly pin execution to a single CPU core on Linux:
```bash
taskset -c 0 ./run.sh register_a.csv register_b.csv matches.csv
```

Verify output format using the provided checker:
```bash
python3 check_format.py matches.csv
```

## Optional: Retraining & Reproducing Evaluation Metrics

The pre-trained model is already included at `models/matching_model.json`. To retrain from scratch and reproduce the Train / Validation / Held-Out Test / 5-Fold CV metrics and `claims.json`:
```bash
python3 train.py register_a.csv register_b.csv sample_key.csv
```
