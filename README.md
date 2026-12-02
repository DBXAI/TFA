# TFA

TFA (*Adapting Tabular Foundation Models for Query Execution Time Prediction*) combines a pretrained tabular foundation model (PTFM) with operator execution modeling. TFA constructs a fixed-length query representation from the physical plan and session configuration. The frozen PTFM produces a base log-time estimate through in-context learning (ICL) with labeled historical queries. A LightGBM residual model refines the estimate using the query representation, base prediction features, and grouped operator features.

## Setup

Tested with Python 3.13.12 on Ubuntu 22.04.5 LTS.

```bash
python -m pip install -r requirements.txt
```

GPU inference requires an NVIDIA GPU with compute capability 8.9 or later, a driver that supports CUDA 12.8, and a C compiler.

## Run

### Evaluate Prediction Accuracy

```bash
python run.py evaluate
```

The command reports test-set Q-error for JOB, CEB, TPC-H, and TPC-DS using the supplied base and operator predictions.

### Predict Query Execution Time

```bash
python run.py predict --workload tpch \
    --input examples/tpch_query.json --output predictions.csv
```

Each input record contains a query ID (`qid`), a physical plan (`plan`) from PostgreSQL `EXPLAIN (FORMAT JSON)`, and a session configuration (`config`). Provide `work_mem` in kB. Use JSONL for multiple queries. The output CSV reports predicted execution times in milliseconds.

TFA downloads the PTFM checkpoint on first use. Pass `--checkpoint` to use a local copy. TFA uses CUDA when a supported GPU is available and otherwise runs on CPU. Use `--batch` for CUDA batches of up to 512 queries.

### Train the Residual Model

```bash
python run.py train --workload job --output fitted
```

The command trains the LightGBM residual model using the supplied out-of-fold (OOF) base and operator predictions.

## Code Structure

```text
run.py             Evaluation, prediction, and residual model training
tfa/               Query representation and prediction models
tfa/acceleration/  Inference optimizations
data/              Encoded training and test sets
models/            Trained models and feature schemas
examples/          Example physical plan and session configuration
```
