"""Runner CV generik untuk baseline scikit-learn (Ridge, SVR, dst.).

Pipeline identik dengan NN: preprocessing skenario, MinMax scaling fitur
per-fold, target tidak di-scale, split KFold dengan seed yang sama.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.config.config import configs, SCENARIOS, ORDINAL_ENCODING
from experiments.k_fold_cv import KFoldCrossValidation
from preprocessing.scenario_pipeline import (
    ScenarioPreprocessor,
    candidate_features,
    build_xy,
)
from utils.helper import selective_feature_scaling


def run_sklearn_baseline(
    capacity,
    scenario,
    estimator_factory,
    model_name,
    hyperparams=None,
    k_folds=5,
    seed=42,
):
    """Latih estimator scikit-learn dengan pipeline CV identik NN.

    Args:
        estimator_factory: callable tanpa argumen yang mengembalikan estimator
            baru (mis. lambda: Ridge(alpha=1.0)).
        model_name: nama model, dipakai untuk nama file output JSON.
        hyperparams: dict hyperparameter untuk dicetak dan disimpan.

    Returns:
        dict hasil training + CV summary.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"Skenario {scenario} tidak dikenal")

    spec = SCENARIOS[scenario]
    feature_set = spec["feature_set"]
    encoding = ORDINAL_ENCODING if feature_set == "ordinal" else "watt"

    cfg = configs["models_config"][capacity]
    target = cfg["target"]
    dataset_path = cfg["dataset_path"]
    use_log = cfg["use_log_transform"]
    encoding_cols = set(configs["preprocessing"]["no_scaling_cols"])

    raw = pd.read_csv(dataset_path, encoding="utf-8-sig")
    kept, _ = candidate_features(raw, feature_set)

    kfold = KFoldCrossValidation(k=k_folds, shuffle=True, random_state=seed)
    folds = []

    print(f"\n{'='*70}")
    print(f"Baseline {model_name} — {capacity} VA — {scenario}")
    print(f"{'='*70}")
    print(f"Dataset: {len(raw)} rows, {k_folds}-fold CV, seed={seed}")
    print(f"Feature set: {feature_set} ({len(kept)} fitur)")
    if hyperparams:
        print(f"Hyperparams: {hyperparams}")
    print()

    for fold_number, (train_idx, val_idx) in enumerate(kfold.split(len(raw)), start=1):
        train_raw = raw.iloc[train_idx].reset_index(drop=True)
        val_raw = raw.iloc[val_idx].reset_index(drop=True)

        pre = ScenarioPreprocessor(feature_set, encoding).fit(train_raw)
        train_df = pre.transform(train_raw)
        val_df = pre.transform(val_raw)

        x_train, y_train, columns = build_xy(train_df, kept, target, use_log)
        x_val, y_val, _ = build_xy(val_df, kept, target, use_log)

        x_train_scaled, x_val_scaled, _, _ = selective_feature_scaling(
            x_train=x_train,
            x_val=x_val,
            x_test=x_val,
            feature_columns=columns,
            encoding_cols=encoding_cols,
        )

        model = estimator_factory().fit(x_train_scaled, y_train)

        y_pred = model.predict(x_val_scaled)
        metrics = KFoldCrossValidation.calculate_metrics(y_val, y_pred)

        folds.append({
            "fold": fold_number,
            "train_samples": len(train_idx),
            "validation_samples": len(val_idx),
            **metrics,
        })

        print(
            f"Fold {fold_number}: "
            f"MAE={metrics['mae']:.4f} "
            f"RMSE={metrics['rmse']:.4f} "
            f"MAPE={metrics['mape']:.2f}% "
            f"R²={metrics['r2']:.4f}"
        )

    summary = {}
    for metric in ["mae", "rmse", "mape", "r2"]:
        values = np.array([f[metric] for f in folds], dtype=float)
        valid = values[np.isfinite(values)]
        summary[metric] = {
            "mean": float(np.mean(valid)) if len(valid) else float("nan"),
            "std": float(np.std(valid, ddof=1)) if len(valid) > 1 else float("nan"),
        }

    print(f"\n{'='*70}")
    print("Summary (mean ± std)")
    print(f"{'='*70}")
    print(f"MAE : {summary['mae']['mean']:6.4f} ± {summary['mae']['std']:5.4f} hari")
    print(f"RMSE: {summary['rmse']['mean']:6.4f} ± {summary['rmse']['std']:5.4f} hari")
    print(f"MAPE: {summary['mape']['mean']:5.2f} ± {summary['mape']['std']:5.2f} %")
    print(f"R²  : {summary['r2']['mean']:7.4f} ± {summary['r2']['std']:6.4f}")

    result = {
        "capacity": capacity,
        "scenario": scenario,
        "feature_set": feature_set,
        "model_type": model_name,
        "hyperparams": hyperparams or {},
        "k_folds": k_folds,
        "seed": seed,
        "features": kept,
        "cv_folds": folds,
        "cv_summary": summary,
    }

    out_dir = Path(f"results/prabayar_{capacity}/{scenario}/baselines")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{model_name}.json"

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nBaseline saved: {out_path}\n")

    return result
