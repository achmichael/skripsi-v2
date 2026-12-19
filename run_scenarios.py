"""Entry point eksperimen 4 skenario x 3 golongan daya.

Contoh:
    python run_scenarios.py --golongan 900 --scenario S1_watt_all
    python run_scenarios.py --all

Output per skenario: results/prabayar_<golongan>/<skenario>/{models,metrics}/
Ringkasan: results/comparison_summary.csv dan results/comparison_summary.md
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.config.config import (
    configs,
    FEATURE_SETS,
    SCENARIOS,
    ORDINAL_ENCODING,
    IG_TOP_K,
    IG_STEPS,
)
from core.losses.mse import MSE
from experiments.k_fold_cv import KFoldCrossValidation
from postprocessing.xai.xai import IntegratedGradients
from preprocessing.scenario_pipeline import (
    ScenarioPreprocessor,
    candidate_features,
    build_xy,
)
from training.trainer import Trainer
from utils.helper import create_model, selective_feature_scaling
from visualization.plots import save_loss_curve, save_fold_metrics_boxplot, save_fold_metrics_barchart

GOLONGAN_ORDER = ["900", "1300", "2200"]
SCENARIO_ORDER = list(SCENARIOS.keys())
METRIC_NAMES = ["mae", "rmse", "mape", "r2"]


def _cfg_train(cfg):
    return {
        "learning_rate": cfg["learning_rate"],
        "batch_size": cfg["batch_size"],
        "l2_lambda": cfg["l2_lambda"],
        "patience": cfg["patience"],
        "min_delta": cfg["min_delta"],
        "clip_value": cfg["clip_value"],
    }


def _hyperparams_to_cfg(base_cfg, hyperparams):
    """Terjemahkan parameter search space menjadi config model."""
    cfg = dict(base_cfg)
    if not hyperparams:
        return cfg

    if hyperparams.get("hidden_layers") is not None:
        cfg["hidden_layers"] = list(hyperparams["hidden_layers"])
    elif hyperparams.get("n_hidden_layers") is not None:
        n_layers = int(hyperparams["n_hidden_layers"])
        layers = [int(hyperparams["hidden_1"])]
        if n_layers == 2 and hyperparams.get("hidden_2") is not None:
            layers.append(int(hyperparams["hidden_2"]))
        cfg["hidden_layers"] = layers

    mapping = {
        "learning_rate": "learning_rate",
        "batch_size": "batch_size",
        "l2": "l2_lambda",
        "l2_lambda": "l2_lambda",
        "patience": "patience",
        "clip_value": "clip_value",
        "min_delta": "min_delta",
    }
    for source, dest in mapping.items():
        value = hyperparams.get(source)
        if value is not None:
            cfg[dest] = value

    return cfg


def _train_model(capacity, cfg, x_train, y_train, x_val, y_val, seed, epochs):
    np.random.seed(int(seed))
    layer_sizes = [x_train.shape[1]] + list(cfg["hidden_layers"]) + [1]
    model = create_model(capacity, layer_sizes)

    np.random.seed(int(seed))
    history, early_stopping = Trainer._train_fold(
        model=model,
        loss=MSE(),
        x_train_np=x_train,
        y_train_np=y_train,
        x_val_np=x_val,
        y_val_np=y_val,
        cfg=_cfg_train(cfg),
        epochs=epochs,
        verbose=False,
    )
    return model, history, early_stopping


def _ig_topk(model, x_scaled, feature_names):
    ig = IntegratedGradients(model=model, baseline_strategy="mean", steps=IG_STEPS)
    baseline = np.mean(x_scaled, axis=0, keepdims=True)
    importance = ig.feature_importance(
        X=np.asarray(x_scaled, dtype=np.float32),
        feature_names=tuple(feature_names),
        baseline=baseline,
    )
    selected = [row["feature"] for row in importance[:IG_TOP_K]]
    return selected, importance


def _summarize(folds):
    summary = {}
    for metric in METRIC_NAMES:
        values = np.array([f[metric] for f in folds], dtype=float)
        valid = values[np.isfinite(values)]
        summary[metric] = {
            "mean": float(np.mean(valid)) if len(valid) else float("nan"),
            "std": float(np.std(valid, ddof=1)) if len(valid) > 1 else float("nan"),
        }
    return summary


def _model_to_dict(model, capacity, selected, scenario, feature_set):
    weights = []
    for layer in model.layers:
        if hasattr(layer, "weights") and hasattr(layer, "biases"):
            weights.append({
                "weights": layer.weights.tolist(),
                "biases": layer.biases.tolist(),
            })
        elif hasattr(layer, "weights"):
            weights.append({"weights": layer.weights.tolist()})

    return {
        "layer_sizes": model.layer_sizes,
        "weights": weights,
        "capacity": capacity,
        "scenario": scenario,
        "feature_set": feature_set,
        "selected_features": selected,
    }


def _run_cv(capacity, scenario, cfg, k_folds=5, seed=42, epochs=1000,
            verbose=False, raw=None):
    """Jalankan k-fold CV skenario dan kembalikan (folds, best, kept, dropped)."""
    spec = SCENARIOS[scenario]
    feature_set = spec["feature_set"]
    do_fs = spec["feature_selection"]
    encoding = ORDINAL_ENCODING if feature_set == "ordinal" else "watt"

    if raw is None:
        raw = pd.read_csv(cfg["dataset_path"], encoding="utf-8-sig")
    kept, dropped = candidate_features(raw, feature_set)

    encoding_cols = set(configs["preprocessing"]["no_scaling_cols"])
    target = cfg["target"]
    use_log = cfg["use_log_transform"]

    kfold = KFoldCrossValidation(k=k_folds, shuffle=True, random_state=seed)

    folds = []
    best = None

    for fold_number, (train_idx, val_idx) in enumerate(
        kfold.split(len(raw)), start=1
    ):
        train_raw = raw.iloc[train_idx].reset_index(drop=True)
        val_raw = raw.iloc[val_idx].reset_index(drop=True)

        pre = ScenarioPreprocessor(feature_set, encoding).fit(train_raw)
        train_df = pre.transform(train_raw)
        val_df = pre.transform(val_raw)

        x_train, y_train, columns = build_xy(train_df, kept, target, use_log)
        x_val, y_val, _ = build_xy(val_df, kept, target, use_log)

        y_train_np = np.asarray(y_train, dtype=np.float32).reshape(-1, 1)
        y_val_np = np.asarray(y_val, dtype=np.float32).reshape(-1, 1)

        x_train_scaled, x_val_scaled, _, scaler = selective_feature_scaling(
            x_train=x_train,
            x_val=x_val,
            x_test=x_val,
            feature_columns=columns,
            encoding_cols=encoding_cols,
        )
        x_train_np = np.asarray(x_train_scaled, dtype=np.float32)
        x_val_np = np.asarray(x_val_scaled, dtype=np.float32)

        selected = list(columns)

        # Feature selection: latih model awal pada train fold, ranking |IG|,
        # pilih top-k, lalu latih ulang pada fitur terpilih (semua dari train).
        if do_fs and len(columns) > IG_TOP_K:
            selector, _, _ = _train_model(
                capacity, cfg, x_train_np, y_train_np, x_val_np, y_val_np,
                seed + fold_number, epochs,
            )
            selected, _ = _ig_topk(selector, x_train_np, columns)

            indices = [columns.index(name) for name in selected]
            x_train = [[row[i] for i in indices] for row in x_train]
            x_val = [[row[i] for i in indices] for row in x_val]

            x_train_scaled, x_val_scaled, _, scaler = selective_feature_scaling(
                x_train=x_train,
                x_val=x_val,
                x_test=x_val,
                feature_columns=selected,
                encoding_cols=encoding_cols,
            )
            x_train_np = np.asarray(x_train_scaled, dtype=np.float32)
            x_val_np = np.asarray(x_val_scaled, dtype=np.float32)

        model, history, early_stopping = _train_model(
            capacity, cfg, x_train_np, y_train_np, x_val_np, y_val_np,
            seed + fold_number, epochs,
        )

        y_pred = model.forward(x_val_np).reshape(-1)
        metrics = KFoldCrossValidation.calculate_metrics(
            y_val_np.reshape(-1), y_pred
        )

        fold_record = {
            "fold": fold_number,
            "train_samples": int(len(train_idx)),
            "validation_samples": int(len(val_idx)),
            "best_epoch": int(early_stopping.best_epoch),
            "best_val_loss": float(early_stopping.best_value),
            "n_features": len(selected),
            "selected_features": selected,
            "history": history,
            **metrics,
        }
        folds.append(fold_record)

        if verbose:
            print(
                f"  Fold {fold_number}: fitur={len(selected)} "
                f"MAE={metrics['mae']:.4f} RMSE={metrics['rmse']:.4f} "
                f"MAPE={metrics['mape']:.2f}% R2={metrics['r2']:.4f}"
            )

        if best is None or early_stopping.best_value < best["best_val_loss"]:
            best = {
                **fold_record,
                "model": model,
                "history": history,
                "scaler": scaler,
                "feature_columns": list(selected),
                "target_col": target,
                "use_log_transform": use_log,
                "data": {
                    "x_train": x_train_np,
                    "y_train": y_train_np,
                    "x_val": x_val_np,
                    "y_val": y_val_np,
                    "x_test": x_val_np,
                    "y_test": y_val_np,
                },
            }

    return folds, best, kept, dropped


def evaluate_hyperparams(capacity, scenario, hidden_layers, trainer_params,
                         k_folds=5, seed=42, epochs=1000):
    """Evaluator untuk grid/random search: kembalikan metrik per fold & best epoch."""
    base_cfg = configs["models_config"][capacity]
    hyperparams = {"hidden_layers": list(hidden_layers)}
    hyperparams.update(trainer_params or {})
    cfg = _hyperparams_to_cfg(base_cfg, hyperparams)

    folds, _, _, _ = _run_cv(
        capacity, scenario, cfg,
        k_folds=k_folds, seed=seed, epochs=epochs, verbose=False,
    )
    return {
        "mae": [float(fold["mae"]) for fold in folds],
        "rmse": [float(fold["rmse"]) for fold in folds],
        "mape": [float(fold["mape"]) for fold in folds],
        "r2": [float(fold["r2"]) for fold in folds],
        "best_epoch": [int(fold["best_epoch"]) for fold in folds],
    }


def run_experiment(capacity, scenario, k_folds=5, seed=42, epochs=1000,
                   hyperparams=None, save=True, include_runtime=False):
    if capacity not in configs["models_config"]:
        raise ValueError(f"Golongan {capacity} tidak tersedia")
    if scenario not in SCENARIOS:
        raise ValueError(f"Skenario {scenario} tidak dikenal")

    base_cfg = configs["models_config"][capacity]
    cfg = _hyperparams_to_cfg(base_cfg, hyperparams)
    spec = SCENARIOS[scenario]
    feature_set = spec["feature_set"]
    do_fs = spec["feature_selection"]
    encoding = ORDINAL_ENCODING if feature_set == "ordinal" else "watt"

    raw = pd.read_csv(cfg["dataset_path"], encoding="utf-8-sig")
    kept, dropped = candidate_features(raw, feature_set)

    print(f"\n{'=' * 70}")
    print(f"{capacity} VA | {scenario} | set={feature_set} | FS={do_fs}")
    print(f"{'=' * 70}")
    print(f"Desain fitur : {len(FEATURE_SETS[feature_set])}")
    print(f"Konstan dibuang: {dropped if dropped else 'tidak ada'}")
    print(f"Fitur kandidat : {len(kept)}")
    print(f"Hidden layers  : {cfg['hidden_layers']}")

    folds, best, kept, dropped = _run_cv(
        capacity, scenario, cfg,
        k_folds=k_folds, seed=seed, epochs=epochs, verbose=True,
    )
    summary = _summarize(folds)

    result = {
        "golongan": capacity,
        "skenario": scenario,
        "feature_set": feature_set,
        "feature_selection": do_fs,
        "ordinal_encoding": encoding,
        "n_features_design": len(FEATURE_SETS[feature_set]),
        "n_features_after_constant": len(kept),
        "n_features_selected": len(best["selected_features"]),
        "dropped_constant": dropped,
        "candidate_features": kept,
        "selected_features": best["selected_features"],
        "best_fold": best["fold"],
        "ig": {"top_k": IG_TOP_K, "steps": IG_STEPS},
        "config": _cfg_train(cfg) | {"hidden_layers": cfg["hidden_layers"]},
        "k_folds": k_folds,
        "seed": seed,
        "folds": folds,
        "cv_summary": summary,
    }

    runtime = {
        "model": best["model"],
        "history": best["history"],
        "scalers": {
            "x_scaler": best["scaler"],
            "use_log": cfg["use_log_transform"],
        },
        "data": best["data"],
        "metadata": {
            "capacity": capacity,
            "scenario": scenario,
            "feature_columns": best["feature_columns"],
            "target_col": best["target_col"],
            "use_log_transform": best["use_log_transform"],
            "epochs_trained": len(best["history"]["train_loss"]),
            "best_epoch": best["best_epoch"],
            "best_val_loss": best["best_val_loss"],
            "k_folds": k_folds,
            "cv_summary": summary,
            "cv_folds": [
                {
                    key: fold[key]
                    for key in (
                        "fold",
                        "train_samples",
                        "validation_samples",
                        "best_epoch",
                        "best_val_loss",
                        "mae",
                        "rmse",
                        "mape",
                        "r2",
                    )
                }
                for fold in folds
            ],
        },
    }

    print(f"\n  CV MAE  : {summary['mae']['mean']:.4f} ± {summary['mae']['std']:.4f}")
    print(f"  CV RMSE : {summary['rmse']['mean']:.4f} ± {summary['rmse']['std']:.4f}")
    print(f"  CV MAPE : {summary['mape']['mean']:.2f} ± {summary['mape']['std']:.2f} %")
    print(f"  CV R2   : {summary['r2']['mean']:.4f} ± {summary['r2']['std']:.4f}")
    print(f"  Fitur terpilih (fold terbaik): {best['selected_features']}")

    if not save:
        if include_runtime:
            result["runtime"] = runtime
        return result

    out_dir = Path(f"results/prabayar_{capacity}/{scenario}")
    metrics_dir = out_dir / "metrics"
    models_dir = out_dir / "models"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    best_model_data = _model_to_dict(
        best["model"], capacity, best["selected_features"], scenario, feature_set
    )
    with open(models_dir / f"model_{capacity}_{scenario}.json", "w") as f:
        json.dump(best_model_data, f, indent=2)

    scaler_data = {
        "x_scaler": best["scaler"],
        "use_log_transform": cfg["use_log_transform"],
        "selected_features": best["selected_features"],
    }
    with open(metrics_dir / "scalers.json", "w") as f:
        json.dump(scaler_data, f, indent=2)

    with open(metrics_dir / "summary.json", "w") as f:
        json.dump(result, f, indent=2)

    # Save visualizations
    # 1. Loss curves per fold (semua fold, bukan hanya best)
    for fold in folds:
        fold_num = fold["fold"]
        if "history" in fold:
            save_loss_curve(
                history=fold["history"],
                save_path=str(metrics_dir / f"loss_curve_fold{fold_num}_{capacity}_{scenario}.png"),
                model_type=f"{capacity}VA {scenario} fold {fold_num}",
            )

    # 2. Boxplot MAE per fold
    fold_metrics = [
        {
            "fold": f["fold"],
            "train_samples": f["train_samples"],
            "validation_samples": f["validation_samples"],
            "best_epoch": f["best_epoch"],
            "best_val_loss": f["best_val_loss"],
            "mae": f["mae"],
            "rmse": f["rmse"],
            "mape": f["mape"],
            "r2": f["r2"],
        }
        for f in folds
    ]

    for metric_name, metric_label in [
        ("mae", "MAE (hari)"),
        ("rmse", "RMSE (hari)"),
        ("mape", "MAPE (%)"),
        ("r2", "R²"),
    ]:
        # Boxplot
        save_fold_metrics_boxplot(
            cv_folds=fold_metrics,
            save_path=str(metrics_dir / f"fold_{metric_name}_boxplot_{capacity}_{scenario}.png"),
            model_type=f"{capacity} VA — {scenario}",
            metric=metric_name,
            metric_label=metric_label,
            title=f"Distribusi {metric_label} per Fold — {capacity} VA {scenario}",
            xlabel=f"{capacity} VA",
        )

        # Bar chart
        save_fold_metrics_barchart(
            cv_folds=fold_metrics,
            save_path=str(metrics_dir / f"fold_{metric_name}_barchart_{capacity}_{scenario}.png"),
            model_type=f"{capacity} VA — {scenario}",
            metric=metric_name,
            metric_label=metric_label,
            title=f"Perbandingan {metric_label} per Fold — {capacity} VA {scenario}",
        )

    if include_runtime:
        result["runtime"] = runtime

    return result


def _load_all_results():
    rows = []
    for path in sorted(Path("results").glob("prabayar_*/S*/metrics/summary.json")):
        with open(path) as f:
            rows.append(json.load(f))
    order_g = {g: i for i, g in enumerate(GOLONGAN_ORDER)}
    order_s = {s: i for i, s in enumerate(SCENARIO_ORDER)}
    rows.sort(key=lambda r: (order_g.get(r["golongan"], 99),
                             order_s.get(r["skenario"], 99)))
    return rows


def write_summary():
    rows = _load_all_results()
    if not rows:
        print("Belum ada hasil untuk dirangkum.")
        return

    records = []
    for r in rows:
        s = r["cv_summary"]
        records.append({
            "golongan": r["golongan"],
            "skenario": r["skenario"],
            "feature_set": r["feature_set"],
            "feature_selection": r["feature_selection"],
            "n_features_awal": r["n_features_design"],
            "n_features_setelah_konstan": r["n_features_after_constant"],
            "n_features_terpilih": r["n_features_selected"],
            "mae_mean": s["mae"]["mean"],
            "mae_std": s["mae"]["std"],
            "rmse_mean": s["rmse"]["mean"],
            "rmse_std": s["rmse"]["std"],
            "mape_mean": s["mape"]["mean"],
            "mape_std": s["mape"]["std"],
            "r2_mean": s["r2"]["mean"],
            "r2_std": s["r2"]["std"],
        })

    df = pd.DataFrame(records)
    csv_path = Path("results/comparison_summary.csv")
    df.to_csv(csv_path, index=False)

    def fmt(r, m):
        return f"{r[f'{m}_mean']:.4f} ± {r[f'{m}_std']:.4f}"

    md_lines = [
        "# Ringkasan Perbandingan Skenario",
        "",
        "| Golongan | Skenario | Fitur awal | Setelah konstan | Terpilih "
        "| MAE (hari) | RMSE (hari) | MAPE (%) | R² |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        mape = f"{r['mape_mean']:.2f} ± {r['mape_std']:.2f}"
        md_lines.append(
            f"| {r['golongan']} | {r['skenario']} | {r['n_features_awal']} "
            f"| {r['n_features_setelah_konstan']} | {r['n_features_terpilih']} "
            f"| {fmt(r, 'mae')} | {fmt(r, 'rmse')} | {mape} | {fmt(r, 'r2')} |"
        )

    md_path = Path("results/comparison_summary.md")
    md_path.write_text("\n".join(md_lines) + "\n")

    feature_json = [
        {
            "golongan": r["golongan"],
            "skenario": r["skenario"],
            "n_features_selected": r["n_features_selected"],
            "dropped_constant": r["dropped_constant"],
            "selected_features": r["selected_features"],
        }
        for r in rows
    ]
    Path("results/final_features.json").write_text(
        json.dumps(feature_json, indent=2)
    )

    feat_lines = ["# Daftar Fitur Final per Golongan x Skenario", ""]
    for r in rows:
        feat_lines.append(
            f"## {r['golongan']} VA — {r['skenario']} "
            f"({r['n_features_selected']} fitur)"
        )
        if r["dropped_constant"]:
            feat_lines.append(
                f"- Dibuang karena konstan: {', '.join(r['dropped_constant'])}"
            )
        feat_lines.append("")
        for index, name in enumerate(r["selected_features"], start=1):
            feat_lines.append(f"{index}. `{name}`")
        feat_lines.append("")
    Path("results/final_features.md").write_text("\n".join(feat_lines) + "\n")

    print(f"\nRingkasan disimpan: {csv_path} dan {md_path}")
    print("Daftar fitur: results/final_features.md dan results/final_features.json")


def main():
    parser = argparse.ArgumentParser(
        description="Eksperimen 4 skenario (WATT/ORDINAL x all/feature-selection)"
    )
    parser.add_argument("--golongan", choices=GOLONGAN_ORDER)
    parser.add_argument("--scenario", choices=SCENARIO_ORDER)
    parser.add_argument("--all", action="store_true", help="Jalankan 12 eksperimen")
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    if args.summary_only:
        write_summary()
        return

    if args.all:
        jobs = [(g, s) for g in GOLONGAN_ORDER for s in SCENARIO_ORDER]
    else:
        if not args.golongan or not args.scenario:
            parser.error("Butuh --golongan dan --scenario, atau --all")
        jobs = [(args.golongan, args.scenario)]

    for capacity, scenario in jobs:
        run_experiment(
            capacity=capacity,
            scenario=scenario,
            k_folds=args.k_folds,
            seed=args.seed,
            epochs=args.epochs,
        )

    write_summary()


if __name__ == "__main__":
    main()
