# ML4G-project2

Solution for Project 2 (cell-type annotation and bulk deconvolution) of Machine Learning for Genomics, ETH Zurich, autumn 2026.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13. Dependencies are listed in `pyproject.toml`, and exact versions are pinned in `uv.lock`.

```
uv sync
```

## Data

Put the competition files (not included) in `data/` at the repo root:

```
data/train_sc.h5ad  data/test_sc.h5ad  data/train_bulk.csv  data/train_bulk_props.csv
data/test_bulk.csv  data/bulk_metadata.csv  data/sample_submission.csv
```

## Reproduce the submission

From the repo root:

```
uv run python -m ml4g_project2.predict
```

This prints the leave-one-patient-out cross-validation score and writes `results/submission.csv`. 

