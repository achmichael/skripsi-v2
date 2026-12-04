import os
import sys
import argparse

from core.config.config import configs, SCENARIOS
from core.config.hyperparameters import get_hyperparameters
from core.losses.mse import MSE
from utils.helper import create_model

from training.trainer import Trainer
from evaluations.evaluator import Evaluator
from postprocessing.xai.xai import IntegratedGradients
from visualization.plots import save_feature_importance_bar, save_fold_metrics_boxplot

import json
import numpy as np


def train_model(capacity, verbose=True):
    if capacity not in configs["models_config"]:
        raise ValueError(f"Capacity {capacity} tidak tersedia")

    cfg = configs["models_config"][capacity]

    # Build model architecture
    num_features = len(cfg["features"])
    layer_sizes = [num_features] + cfg["hidden_layers"] + [1]

    model = create_model(capacity, layer_sizes)

    loss = MSE()
    if verbose:
        print("Using Standard MSE Loss")

    # Train model with 5-fold cross-validation
    result = Trainer.fit(
        model=model,
        loss=loss,
        capacity=capacity,
        epochs=1000,
        k_folds=5,
        verbose=verbose
    )

    return result


def train_model_scenario(capacity, scenario):
    """Latih model memakai pipeline skenario (feature set + IG selection)."""
    if capacity not in configs["models_config"]:
        raise ValueError(f"Capacity {capacity} tidak tersedia")
    if scenario not in SCENARIOS:
        raise ValueError(f"Skenario {scenario} tidak dikenal")

    from run_scenarios import run_experiment

    hyperparams = get_hyperparameters(capacity, scenario)

    result = run_experiment(
        capacity=capacity,
        scenario=scenario,
        k_folds=5,
        seed=42,
        epochs=1000,
        hyperparams=hyperparams,
        save=True,
        include_runtime=True,
    )
    runtime = result.pop("runtime")

    return {
        "model": runtime["model"],
        "history": runtime["history"],
        "scalers": runtime["scalers"],
        "data": runtime["data"],
        "metadata": runtime["metadata"],
        "scenario_result": result,
    }


def log_preprocessed_samples(result, capacity, n_samples=3, dataset_key="x_train"):
    """Menampilkan nilai seluruh fitur hasil preprocessing untuk n_samples data."""
    data = result.get("data", {})
    if dataset_key not in data:
        print(f"[WARNING] Dataset '{dataset_key}' tidak ditemukan pada result['data'].")
        return

    X = np.asarray(data[dataset_key])
    n_samples = min(n_samples, len(X))
    samples = X[:n_samples]

    feature_names = result.get("metadata", {}).get(
        "feature_columns",
        configs["models_config"][capacity]["features"]
    )

    total_width = 55 + (15 * n_samples)
    print(f"\n{'=' * total_width}")
    print(
        f"LOG FITUR HASIL PREPROCESSING - {capacity} VA "
        f"(Split: {dataset_key} | Total Fitur: {len(feature_names)} | {n_samples} Sampel)"
    )
    print(f"{'=' * total_width}")

    header = f"{'No':<4} {'Nama Fitur':<50}"
    for i in range(n_samples):
        header += f" {f'Sampel {i + 1}':>14}"
    print(header)
    print("-" * total_width)

    for feat_idx, feat_name in enumerate(feature_names):
        row = f"{feat_idx + 1:<4} {feat_name:<50}"
        for sample_idx in range(n_samples):
            val = samples[sample_idx, feat_idx]
            row += f" {val:>14.6f}"
        print(row)

    print(f"{'=' * total_width}\n")


def evaluate_model(result, capacity, verbose=True, metrics_dir=None):
    metrics_dir = metrics_dir or configs["models_config"][capacity]["metrics_dir"]

    # Create evaluator
    evaluator = Evaluator(
        model=result['model'],
        scalers=result['scalers'],
        metadata=result['metadata']
    )

    # Evaluate all sets
    eval_results = evaluator.evaluate_all(
        data=result['data'],
        save_dir=metrics_dir,
        verbose=verbose
    )

    # Save training curves
    loss_curve_path = os.path.join(metrics_dir, f"loss_curve_{capacity}va.png")
    evaluator.save_training_curves(
        history=result['history'],
        save_path=loss_curve_path
    )

    # Save per-fold metric boxplot (one image per metric, all folds)
    fold_metrics = [
        ("mae", "MAE (hari)"),
        ("rmse", "RMSE (hari)"),
        ("mape", "MAPE (%)"),
        ("r2", "R²"),
    ]
    for metric, label in fold_metrics:
        save_fold_metrics_boxplot(
            cv_folds=result['metadata']['cv_folds'],
            save_path=os.path.join(
                metrics_dir,
                f"fold_{metric}_boxplot_{capacity}va.png",
            ),
            model_type=f"{capacity} VA",
            metric=metric,
            metric_label=label,
            title=f"Distribusi {label} per Fold — {capacity} VA",
            xlabel="Kapasitas",
        )

    return eval_results


def analyze_features(result, capacity, n_samples=50, verbose=True,
                     metrics_dir=None):
    if verbose:
        print(f"\n{'='*60}")
        print(f"Feature Importance Analysis - {capacity} VA")
        print(f"{'='*60}\n")

    metrics_dir = metrics_dir or configs["models_config"][capacity]["metrics_dir"]

    # Ambil sample dari test set
    x_test = result['data']['x_test']
    n_samples = min(n_samples, len(x_test))
    x_sample = x_test[:n_samples]

    # Compute baseline (mean dari training set)
    x_train = result['data']['x_train']
    baseline = np.mean(x_train, axis=0, keepdims=True)  # Shape: (1, n_features)

    # Integrated Gradients
    ig = IntegratedGradients(
        model=result['model'],
        baseline_strategy="mean",
        steps=50
    )

    if verbose:
        print(f"Computing Integrated Gradients for {n_samples} samples...")

    feature_names = result['metadata']['feature_columns']
    importance = ig.feature_importance(
        X=x_sample,
        feature_names=tuple(feature_names),
        baseline=baseline
    )

    # Save feature importance
    importance_path = os.path.join(metrics_dir, f"feature_importance_{capacity}va.json")
    with open(importance_path, 'w') as f:
        json.dump(importance, f, indent=2, ensure_ascii=False)

    importance_plot_path = os.path.join(
        metrics_dir,
        f"feature_importance_{capacity}va.png",
    )
    save_feature_importance_bar(
        importance,
        importance_plot_path,
        f"{capacity} VA",
    )

    if verbose:
        print(f"\nTop 10 Most Important Features:")
        print(f"{'Rank':<6} {'Feature':<50} {'Importance (%)':<15}")
        print("-" * 75)
        for i, feat in enumerate(importance[:72], 1):
            print(f"{i:<6} {feat['feature']:<50} {feat['relative_importance_pct']:<15.2f}")

        print(f"\nFeature importance saved to: {importance_path}")

    return importance


def main():
    parser = argparse.ArgumentParser(
        description="Training Neural Network untuk Prediksi Durasi Token Listrik"
    )
    parser.add_argument(
        "--capacity",
        nargs="+",
        choices=["900", "1300", "2200"],
        help="Capacity VA yang akan di-train (bisa multiple)"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Train semua capacity"
    )
    parser.add_argument(
        "--scenario",
        choices=list(SCENARIOS.keys()),
        help="Skenario fitur (S1..S4); default pipeline lama"
    )
    parser.add_argument(
        "--no-analysis",
        action="store_true",
        help="Skip feature importance analysis"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Print detailed progress"
    )

    args = parser.parse_args()

    # Determine capacities to train
    if args.all:
        capacities = ["900", "1300", "2200"]
    elif args.capacity:
        capacities = args.capacity
    else:
        print("Error: Harap specify --capacity atau --all")
        parser.print_help()
        sys.exit(1)

    print("\n" + "="*60)
    print("TRAINING PIPELINE - PREDIKSI DURASI TOKEN LISTRIK")
    print("="*60)
    print(f"Capacities: {', '.join(capacities)} VA")
    print(f"Scenario: {args.scenario or 'default (pipeline lama)'}")
    print("Loss Function: MSE")
    print(f"Feature Analysis: {'Enabled' if not args.no_analysis else 'Disabled'}")
    print("="*60 + "\n")

    results = {}

    # Train each capacity
    for capacity in capacities:
        try:
            # Training
            if args.scenario:
                metrics_dir = os.path.join(
                    "results", f"prabayar_{capacity}", args.scenario, "metrics"
                )
                train_result = train_model_scenario(
                    capacity=capacity,
                    scenario=args.scenario,
                )
            else:
                metrics_dir = configs["models_config"][capacity]["metrics_dir"]
                train_result = train_model(
                    capacity=capacity,
                    verbose=args.verbose
                )

            # Log 3 sampel seluruh fitur setelah preprocessing
            log_preprocessed_samples(
                result=train_result,
                capacity=capacity,
                n_samples=3,
                dataset_key="x_train"
            )

            # Evaluation
            eval_result = evaluate_model(
                result=train_result,
                capacity=capacity,
                verbose=args.verbose,
                metrics_dir=metrics_dir,
            )

            # Feature importance analysis
            if not args.no_analysis:
                importance = analyze_features(
                    result=train_result,
                    capacity=capacity,
                    n_samples=50,
                    verbose=args.verbose,
                    metrics_dir=metrics_dir,
                )
                train_result['feature_importance'] = importance

            results[capacity] = {
                'training': train_result,
                'evaluation': eval_result
            }

        except Exception as e:
            print(f"\nError training model {capacity} VA: {str(e)}")
            import traceback
            traceback.print_exc()
            continue

    # Summary
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)

    for capacity, res in results.items():
        metadata = res['training']['metadata']
        cv = metadata['cv_summary']

        print(f"\n{capacity} VA ({metadata['k_folds']}-fold CV):")
        print(f"  MAE:  {cv['mae']['mean']:.4f} ± {cv['mae']['std']:.4f} hari")
        print(f"  RMSE: {cv['rmse']['mean']:.4f} ± {cv['rmse']['std']:.4f} hari")
        print(f"  MAPE: {cv['mape']['mean']:.2f} ± {cv['mape']['std']:.2f} %")
        print(f"  R²:   {cv['r2']['mean']:.4f} ± {cv['r2']['std']:.4f}")
        print(f"  Epochs (best fold): {metadata['epochs_trained']}")

    print("\n" + "="*60)
    print("Training pipeline completed successfully!")
    print("="*60 + "\n")

    return results


if __name__ == "__main__":
    main()
