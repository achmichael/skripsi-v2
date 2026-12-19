"""Baseline models untuk perbandingan dengan skenario S1-S4.

Usage:
    python experiments/baselines.py --golongan 900 --scenario S1_watt_all
    python experiments/baselines.py --all --scenario S3_ordinal_all

Output: results/baselines_{capacity}_{scenario}.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.config.config import configs, SCENARIOS, ORDINAL_ENCODING
from experiments.k_fold_cv import KFoldCrossValidation
from preprocessing.scenario_pipeline import ScenarioPreprocessor, candidate_features


def _mean_predictor(y_train, y_val):
    mean = float(np.mean(y_train))
    pred = np.full_like(y_val, mean, dtype=float)
    return pred


def _physics_baseline(val_df):
    if "Estimasi_Fisika_Durasi_Hari" not in val_df.columns:
        raise ValueError("Estimasi_Fisika_Durasi_Hari tidak ditemukan")
    pred = val_df["Estimasi_Fisika_Durasi_Hari"].values.astype(float)
    pred = np.maximum(pred, 0.1)
    return pred


def _linear_regression(x_train, y_train, x_val):
    x_train_np = np.asarray(x_train, dtype=float)
    y_train_np = np.asarray(y_train, dtype=float).reshape(-1, 1)
    x_val_np = np.asarray(x_val, dtype=float)

    x_train_aug = np.hstack([np.ones((x_train_np.shape[0], 1)), x_train_np])
    x_val_aug = np.hstack([np.ones((x_val_np.shape[0], 1)), x_val_np])

    coef, residuals, rank, s = np.linalg.lstsq(x_train_aug, y_train_np, rcond=None)
    pred = (x_val_aug @ coef).reshape(-1)
    return pred


def run_baselines(capacity, scenario="S1_watt_all", k_folds=5, seed=42):
    if scenario not in SCENARIOS:
        raise ValueError(f"Skenario {scenario} tidak dikenal")
    spec = SCENARIOS[scenario]
    feature_set = spec["feature_set"]
    encoding = ORDINAL_ENCODING if feature_set == "ordinal" else "watt"

    cfg = configs["models_config"][capacity]
    target = cfg["target"]
    dataset_path = cfg["dataset_path"]

    raw = pd.read_csv(dataset_path, encoding="utf-8-sig")
    kept_features, _ = candidate_features(raw, feature_set)
    regression_name = f"linear_regression_{feature_set}"

    kfold = KFoldCrossValidation(k=k_folds, shuffle=True, random_state=seed)

    results = {
        "capacity": capacity,
        "scenario": scenario,
        "feature_set": feature_set,
        "feature_selection": spec["feature_selection"],
        "n_samples": len(raw),
        "k_folds": k_folds,
        "seed": seed,
        "target": target,
        f"feature_set_{feature_set}": kept_features,
        "baselines": {
            "mean_predictor": {"folds": []},
            "physics_baseline": {"folds": []},
            regression_name: {"folds": []},
        },
    }

    print(f"\n{'='*70}")
    print(f"Baseline Models — {capacity} VA — {scenario}")
    print(f"{'='*70}")
    print(f"Dataset: {len(raw)} rows, {k_folds}-fold CV, seed={seed}")
    print(f"Target: {target}")
    print(f"Feature set: {feature_set} ({len(kept_features)} fitur)")
    print()

    for fold_number, (train_idx, val_idx) in enumerate(
        kfold.split(len(raw)), start=1
    ):
        train_raw = raw.iloc[train_idx].reset_index(drop=True)
        val_raw = raw.iloc[val_idx].reset_index(drop=True)

        prep = ScenarioPreprocessor(feature_set, encoding).fit(train_raw)
        train_df = prep.transform(train_raw)
        val_df = prep.transform(val_raw)

        y_train = train_df[target].values.astype(float)
        y_val = val_df[target].values.astype(float)

        x_train = train_df[kept_features].values.tolist()
        x_val = val_df[kept_features].values.tolist()

        # 1. Mean predictor
        pred_mean = _mean_predictor(y_train, y_val)
        metrics_mean = KFoldCrossValidation.calculate_metrics(y_val, pred_mean)
        results["baselines"]["mean_predictor"]["folds"].append({
            "fold": fold_number,
            **metrics_mean,
        })

        # 2. Physics baseline (Estimasi_Fisika_Durasi_Hari)
        pred_physics = _physics_baseline(val_df)
        metrics_physics = KFoldCrossValidation.calculate_metrics(y_val, pred_physics)
        results["baselines"]["physics_baseline"]["folds"].append({
            "fold": fold_number,
            **metrics_physics,
        })

        # 3. Linear regression on the selected scenario's feature set
        pred_linreg = _linear_regression(x_train, y_train, x_val)
        metrics_linreg = KFoldCrossValidation.calculate_metrics(y_val, pred_linreg)
        results["baselines"][regression_name]["folds"].append({
            "fold": fold_number,
            **metrics_linreg,
        })

        print(f"Fold {fold_number}:")
        print(f"  Mean predictor       : MAE={metrics_mean['mae']:.4f}")
        print(f"  Physics baseline     : MAE={metrics_physics['mae']:.4f}")
        print(f"  Linear regression    : MAE={metrics_linreg['mae']:.4f}")

    # Compute summary (mean ± std)
    for baseline_name, baseline_data in results["baselines"].items():
        folds = baseline_data["folds"]
        summary = {}
        for metric in ["mae", "rmse", "mape", "r2"]:
            values = np.array([f[metric] for f in folds], dtype=float)
            valid = values[np.isfinite(values)]
            summary[metric] = {
                "mean": float(np.mean(valid)) if len(valid) else float("nan"),
                "std": float(np.std(valid, ddof=1)) if len(valid) > 1 else float("nan"),
            }
        baseline_data["summary"] = summary

    print(f"\n{'='*70}")
    print("Summary (mean ± std)")
    print(f"{'='*70}")
    for baseline_name, baseline_data in results["baselines"].items():
        s = baseline_data["summary"]
        print(f"{baseline_name:30s}: MAE={s['mae']['mean']:6.4f}±{s['mae']['std']:5.4f} "
              f"RMSE={s['rmse']['mean']:6.4f}±{s['rmse']['std']:5.4f} "
              f"MAPE={s['mape']['mean']:5.2f}±{s['mape']['std']:5.2f}% "
              f"R²={s['r2']['mean']:7.4f}±{s['r2']['std']:6.4f}")

    scenario_summary_path = Path(
        f"results/prabayar_{capacity}/{scenario}/metrics/summary.json"
    )
    if scenario_summary_path.exists():
        with open(scenario_summary_path) as f:
            scenario_summary = json.load(f)
        results["scenario_model"] = scenario_summary["cv_summary"]
        model_s = scenario_summary["cv_summary"]
        print(
            f"\nModel {scenario:16s}: "
            f"MAE={model_s['mae']['mean']:6.4f}±{model_s['mae']['std']:5.4f} "
            f"RMSE={model_s['rmse']['mean']:6.4f}±{model_s['rmse']['std']:5.4f} "
            f"MAPE={model_s['mape']['mean']:5.2f}±{model_s['mape']['std']:5.2f}% "
            f"R²={model_s['r2']['mean']:7.4f}±{model_s['r2']['std']:6.4f}"
        )
    else:
        print(
            f"\nModel {scenario} belum ada di {scenario_summary_path}; "
            "jalankan run_scenarios.py terlebih dahulu untuk perbandingan."
        )

    out_path = Path(f"results/baselines_{capacity}_{scenario}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nBaseline results saved: {out_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Baseline models")
    parser.add_argument("--golongan", choices=["900", "1300", "2200"])
    parser.add_argument("--all", action="store_true")
    parser.add_argument(
        "--scenario",
        choices=list(SCENARIOS.keys()),
        default="S1_watt_all",
        help="Skenario yang dijadikan pembanding baseline",
    )
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.all:
        capacities = ["900", "1300", "2200"]
    else:
        if not args.golongan:
            parser.error("Butuh --golongan atau --all")
        capacities = [args.golongan]

    for capacity in capacities:
        run_baselines(
            capacity,
            scenario=args.scenario,
            k_folds=args.k_folds,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
