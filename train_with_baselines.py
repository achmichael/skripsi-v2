"""Train NN + baseline regresi dalam satu run untuk perbandingan fair."""
import argparse
import json
import sys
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
from utils.helper import transform_selective
from baselines.linear_regression import train_baseline
from baselines.svr_regression import train_svr_baseline


def write_detail_testing(capacity, scenario):
    """Tulis tabel detail MAE per data uji (fold terbaik) baseline fisika vs NN.

    Memakai ulang model NN + scaler yang sudah tersimpan, pada fold validasi
    terbaik, sehingga baseline dan NN dievaluasi pada baris data uji yang sama.

    Output: results/prabayar_<capacity>/<scenario>/detail_testing_baseline_vs_nn.csv
    """
    summary_path = Path(
        f"results/prabayar_{capacity}/{scenario}/metrics/summary.json"
    )
    scaler_path = Path(
        f"results/prabayar_{capacity}/{scenario}/metrics/scalers.json"
    )
    model_path = Path(
        f"results/prabayar_{capacity}/{scenario}/models/"
        f"model_{capacity}_{scenario}.json"
    )

    if not (summary_path.exists() and scaler_path.exists() and model_path.exists()):
        print(
            f"\n[detail] Artefak NN {capacity} VA {scenario} belum lengkap, "
            "tabel detail dilewati."
        )
        return None

    with open(summary_path) as f:
        summary = json.load(f)
    with open(scaler_path) as f:
        scalers = json.load(f)

    cfg = configs["models_config"][capacity]
    spec = SCENARIOS[scenario]
    feature_set = spec["feature_set"]
    encoding = ORDINAL_ENCODING if feature_set == "ordinal" else "watt"

    raw = pd.read_csv(cfg["dataset_path"], encoding="utf-8-sig")
    kept, _ = candidate_features(raw, feature_set)

    # Split yang sama dengan run NN (seed & k-fold tersimpan di summary).
    kfold = KFoldCrossValidation(
        k=summary["k_folds"],
        shuffle=True,
        random_state=summary["seed"],
    )
    best_fold = summary["best_fold"]

    train_idx = val_idx = None
    for fold_number, (tr, va) in enumerate(kfold.split(len(raw)), start=1):
        if fold_number == best_fold:
            train_idx, val_idx = tr, va
            break

    train_raw = raw.iloc[train_idx].reset_index(drop=True)
    val_raw = raw.iloc[val_idx].reset_index(drop=True)

    pre = ScenarioPreprocessor(feature_set, encoding).fit(train_raw)
    val_df = pre.transform(val_raw)

    if "Estimasi_Fisika_Durasi_Hari" not in val_df.columns:
        raise ValueError("Estimasi_Fisika_Durasi_Hari tidak ditemukan di data uji")

    x_val, y_val, columns = build_xy(
        val_df, kept, cfg["target"], cfg["use_log_transform"]
    )

    selected = scalers["selected_features"]
    indices = [columns.index(name) for name in selected]
    x_selected = [[row[i] for i in indices] for row in x_val]
    x_scaled = np.asarray(
        transform_selective(x_selected, scalers["x_scaler"]),
        dtype=np.float32,
    )

    from predict import load_model

    model = load_model(str(model_path), capacity)
    y_pred_nn = model.forward(x_scaled).reshape(-1)

    y_true = np.asarray(y_val, dtype=float)
    y_pred_baseline = np.maximum(
        val_df["Estimasi_Fisika_Durasi_Hari"].values.astype(float),
        0.1,
    )

    abs_baseline = np.abs(y_true - y_pred_baseline)
    abs_nn = np.abs(y_true - y_pred_nn)

    detail = pd.DataFrame({
        "No": np.arange(1, len(y_true) + 1),
        "Baris_Data": np.asarray(val_idx) + 1,
        "Aktual_Hari": y_true,
        "Prediksi_Baseline_Fisika": y_pred_baseline,
        "AbsError_Baseline": abs_baseline,
        "Prediksi_NN": y_pred_nn,
        "AbsError_NN": abs_nn,
    }).round(4)

    out_path = Path(
        f"results/prabayar_{capacity}/{scenario}/"
        "detail_testing_baseline_vs_nn.csv"
    )
    detail.to_csv(out_path, index=False)

    mae_baseline = float(np.mean(abs_baseline))
    mae_nn = float(np.mean(abs_nn))

    print(
        f"\n[detail] {capacity} VA — {scenario} — fold {best_fold} "
        f"({len(y_true)} data uji)"
    )
    print(f"  MAE baseline fisika : {mae_baseline:.4f} hari")
    print(f"  MAE NN              : {mae_nn:.4f} hari")
    print(f"  Tabel per data      : {out_path}")

    return {
        "capacity": capacity,
        "scenario": scenario,
        "fold": best_fold,
        "n_samples": len(y_true),
        "mae_baseline": mae_baseline,
        "mae_nn": mae_nn,
        "path": str(out_path),
    }


def load_nn_summary(capacity, scenario):
    path = Path(f"results/prabayar_{capacity}/{scenario}/metrics/summary.json")
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def build_comparison_rows(capacity, scenario, ridge_result, svr_result):
    """Susun baris perbandingan 3 metode: Ridge, SVR, NN."""
    nn_summary = load_nn_summary(capacity, scenario)

    methods = [
        ("Ridge Regression", ridge_result["cv_summary"]),
        ("SVR", svr_result["cv_summary"]),
    ]
    if nn_summary is not None:
        methods.append(("Neural Network (NN)", nn_summary["cv_summary"]))

    rows = []
    for name, s in methods:
        rows.append({
            "Golongan_VA": capacity,
            "Skenario": scenario,
            "Metode": name,
            **{
                f"{metric.upper()}_{stat}": s[metric][stat]
                for metric in ("mae", "rmse", "mape", "r2")
                for stat in ("mean", "std")
            },
        })
    return rows


def print_comparison(capacity, scenario, rows):
    print(f"\nPerbandingan 3 Metode — {capacity} VA — {scenario}")
    header = (
        f"{'Metode':<22} {'MAE (hari)':>18} {'RMSE (hari)':>18} "
        f"{'MAPE (%)':>16} {'R²':>18}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['Metode']:<22} "
            f"{row['MAE_mean']:>8.4f}±{row['MAE_std']:<8.4f} "
            f"{row['RMSE_mean']:>8.4f}±{row['RMSE_std']:<8.4f} "
            f"{row['MAPE_mean']:>7.2f}±{row['MAPE_std']:<7.2f} "
            f"{row['R2_mean']:>8.4f}±{row['R2_std']:<8.4f}"
        )
    if len(rows) < 3:
        print("  (NN belum dilatih, perbandingan hanya Ridge vs SVR)")


def main():
    parser = argparse.ArgumentParser(
        description="Train Ridge + SVR, bandingkan dengan NN (3 metode)"
    )
    parser.add_argument(
        "--capacity",
        nargs="+",
        choices=["900", "1300", "2200"],
        help="Capacity VA"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Train semua capacity"
    )
    parser.add_argument(
        "--scenario",
        choices=list(SCENARIOS.keys()),
        required=True,
        help="Skenario fitur (S1_watt_all, S2_watt_fs, S3_ordinal_all, S4_ordinal_fs)"
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Regularisasi L2 Ridge (default: 1.0)"
    )
    parser.add_argument(
        "--svr-c",
        type=float,
        default=1.0,
        help="Parameter C SVR (default: 1.0)"
    )
    parser.add_argument(
        "--svr-epsilon",
        type=float,
        default=0.1,
        help="Epsilon tube SVR dalam satuan hari (default: 0.1)"
    )
    parser.add_argument(
        "--svr-gamma",
        default="scale",
        help="Gamma kernel SVR: 'scale', 'auto', atau angka (default: scale)"
    )
    parser.add_argument(
        "--svr-kernel",
        default="rbf",
        choices=["rbf", "linear", "poly", "sigmoid"],
        help="Kernel SVR (default: rbf)"
    )
    parser.add_argument(
        "--k-folds",
        type=int,
        default=5,
        help="Jumlah fold CV (default: 5)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--no-detail",
        action="store_true",
        help="Lewati tabel detail MAE per data uji (baseline fisika vs NN)"
    )

    args = parser.parse_args()

    try:
        svr_gamma = float(args.svr_gamma)
    except ValueError:
        svr_gamma = args.svr_gamma

    if args.all:
        capacities = ["900", "1300", "2200"]
    elif args.capacity:
        capacities = args.capacity
    else:
        print("Error: Harap specify --capacity atau --all")
        parser.print_help()
        sys.exit(1)

    print("\n" + "="*70)
    print("PERBANDINGAN 3 METODE: RIDGE REGRESSION vs SVR vs NEURAL NETWORK")
    print("="*70)
    print(f"Capacities: {', '.join(capacities)} VA")
    print(f"Scenario: {args.scenario}")
    print(f"Ridge alpha (L2): {args.alpha}")
    print(
        f"SVR: kernel={args.svr_kernel}, C={args.svr_c}, "
        f"epsilon={args.svr_epsilon}, gamma={svr_gamma}"
    )
    print(f"K-folds: {args.k_folds}, Seed: {args.seed}")
    print("="*70 + "\n")

    results = {}
    comparison_rows = []

    for capacity in capacities:
        ridge_result = None
        try:
            ridge_result = train_baseline(
                capacity=capacity,
                scenario=args.scenario,
                alpha=args.alpha,
                k_folds=args.k_folds,
                seed=args.seed,
            )
        except Exception as e:
            print(f"\nError training Ridge for {capacity} VA: {e}")
            import traceback
            traceback.print_exc()

        svr_result = None
        try:
            svr_result = train_svr_baseline(
                capacity=capacity,
                scenario=args.scenario,
                C=args.svr_c,
                epsilon=args.svr_epsilon,
                gamma=svr_gamma,
                kernel=args.svr_kernel,
                k_folds=args.k_folds,
                seed=args.seed,
            )
        except Exception as e:
            print(f"\nError training SVR for {capacity} VA: {e}")
            import traceback
            traceback.print_exc()

        results[capacity] = {"ridge": ridge_result, "svr": svr_result}

        if ridge_result is not None and svr_result is not None:
            rows = build_comparison_rows(
                capacity, args.scenario, ridge_result, svr_result
            )
            comparison_rows.extend(rows)
            print_comparison(capacity, args.scenario, rows)

    print("\n" + "="*70)
    print("BASELINE TRAINING SUMMARY")
    print("="*70)

    for capacity, res in results.items():
        for label, key in (("Ridge", "ridge"), ("SVR", "svr")):
            if res[key] is None:
                continue
            s = res[key]["cv_summary"]
            print(
                f"\n{capacity} VA {label}: "
                f"MAE={s['mae']['mean']:6.4f}±{s['mae']['std']:5.4f} "
                f"RMSE={s['rmse']['mean']:6.4f}±{s['rmse']['std']:5.4f} "
                f"MAPE={s['mape']['mean']:5.2f}±{s['mape']['std']:5.2f}% "
                f"R²={s['r2']['mean']:7.4f}±{s['r2']['std']:6.4f}"
            )

    if comparison_rows:
        out_csv = Path(f"results/comparison_3metode_{args.scenario}.csv")
        pd.DataFrame(comparison_rows).to_csv(out_csv, index=False)
        print(f"\nTabel perbandingan 3 metode disimpan: {out_csv}")

    nn_summary_path = Path(f"results/prabayar_{capacities[0]}/{args.scenario}/metrics/summary.json")
    if not nn_summary_path.exists():
        print(f"\nNN belum dilatih. Jalankan: python train.py --capacity {' '.join(capacities)} --scenario {args.scenario}")

    if not args.no_detail:
        for capacity in capacities:
            write_detail_testing(capacity, args.scenario)

    print("\n" + "="*70)
    print("Baseline training completed!")
    print("="*70 + "\n")

    return results


if __name__ == "__main__":
    main()
