# TFA

TFA (*Adapting Tabular Foundation Models for Query Execution Time Prediction*) combines a pretrained tabular foundation model (PTFM) with operator execution modeling. TFA constructs a fixed-length query representation from the physical plan and session configuration. The frozen PTFM produces a base log-time estimate through in-context learning (ICL) with labeled historical queries. A LightGBM residual model refines the estimate using the query representation, base prediction features, and grouped operator features.

## Setup

Tested with Python 3.13.12 on Ubuntu 22.04.5 LTS.

```bash
python -m pip install -r requirements.txt
```

GPU inference requires an NVIDIA GPU with compute capability 8.9 or later, a driver that supports CUDA 12.8, and a C compiler.

## Run

### Predict Query Execution Time

```bash
python run.py predict --workload tpch \
    --input data/examples/tpch_query.json --output predictions.csv
```

The command predicts execution times from PostgreSQL plans and session settings. It reports the predictions in milliseconds.

TFA downloads the PTFM checkpoint on first use. Pass `--checkpoint` to use a local copy.

### Train and Test a Model

Train and test a new model on the bundled JOB dataset.

```bash
python run.py train --workload job --output fitted
python run.py evaluate --workload job --models fitted
```

The training command fits the operator and residual models and uses the validation split for model selection. The evaluation command loads the models from `fitted/` and reports Q-error on the test split.

For your own workload, organize the training, validation, and test splits under `my_data/my_workload/`, following the layout in `data/dataset/`. Use PostgreSQL execution plans with runtime statistics, session settings, and measured execution times.

```bash
python run.py train --dataset my_data --workload my_workload --output fitted_custom
python run.py evaluate --dataset my_data --workload my_workload --models fitted_custom
```

Both commands use the same dataset and workload. The second command tests the newly trained models saved in `fitted_custom/`.

### Prepare a Dataset

```bash
python run.py prepare-data --output collected_pairs.jsonl
python run.py prepare-data --sql-dir input_sql --output new_pairs.jsonl
```

The first command exports the collected SQL and configuration assignments. The second assigns configurations and splits to a new pool of runnable SQL queries. Run those queries in PostgreSQL to collect plans and execution times before training.

### Evaluate Prediction Accuracy

```bash
python run.py evaluate
```

The command evaluates the trained models supplied in `saved_models/`.

## Code Structure

```text
run.py                   Dataset preparation, training, evaluation, and prediction
tfa/                     Query representation and prediction models
tfa/acceleration/        Inference optimizations
data/prepare/            Dataset preparation code and configuration ranges
data/sql/                JOB and CEB queries, and TPC-H and TPC-DS query templates
data/dataset/            Collected training, validation, and test data
data/examples/           Example physical plan and session configuration
saved_models/            Trained models and evaluation inputs
```
