# Training pipeline

Run everything from `audio-engine/` with the training extras installed
(`pip install -r requirements-train.txt`, Python 3.11).

## Benchmark

    python -m training.train_benchmark --data-dir <path>/ourdataset/train

- Reads the existing `train_kfoldK/` and `test_kfoldK/` folders (`--fold-source dirs`, default),
  or builds a reproducible stratified split with `--fold-source generate`.
- If those fold folders are unavailable, it reads the repository's `data/labels/training-*.txt`
  manifests and creates seeded stratified folds from matching WAV recordings under `--data-dir`.
- Features come from `app/features.py` (2000 Hz, 5 s windows), the same code the API will use.
  They are cached in `<data-dir>/_feature_cache/`; changing any feature setting starts a new cache.
- Metrics are computed per **recording** (window probabilities are averaged per file).
- Every model gets one MLflow run (per-fold + mean/std metrics, confusion matrix). The winner is
  the highest mean `recall_pathological` among models with mean specificity >= `--min-specificity`
  (default 0.5), refitted on all data and saved to `models/best_model.joblib` + `best_model.json`.
- MLflow server: `docker compose up -d mlflow-server`, then open http://localhost:5000.
  Override with `--tracking-uri` or `MLFLOW_TRACKING_URI`.

## Adding a model

Add a `ModelSpec` to `MODEL_SPECS` in `train_benchmark.py` (an object with `fit` and `predict_proba`).

## Tests

    pytest tests/test_features.py            # light, runs in CI
    pytest tests/test_training.py            # needs requirements-train.txt, uses synthetic audio
