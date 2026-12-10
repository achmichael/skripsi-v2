# experiments/grid_search.py

import csv
import math
from copy import deepcopy
from itertools import product
from concurrent.futures import ThreadPoolExecutor, as_completed
from experiments.k_fold_cv import KFoldCrossValidation
from experiments.search_space import SEARCH_SPACE

import numpy as np


class GridSearch:
    """
    Hyperparameter tuning untuk neural network (1 atau 2 hidden layer)
    menggunakan pendekatan Full Grid Search.

    Setiap kombinasi dievaluasi dengan k-fold cross-validation yang sama
    seperti pipeline utama (train.py): scaling fit per fold, model baru per
    fold, dan metrik dihitung pada skala target asli.

    Kontrak yang diasumsikan:
        model_factory(input_size=..., hidden_layers=[h1] atau [h1, h2]) -> model
        trainer_factory(**trainer_params)                               -> trainer
        trainer.fit(model=, X_train=, y_train=, X_val=, y_val=)
            -> (model, history, best_epoch)

    trainer_param_map:
        Pemetaan nama hyperparameter di search space -> nama argumen di
        Trainer Anda. Contoh: {"l2": "l2_lambda", "patience": "tolerance"}.
        Nama yang tidak ada di map dipakai apa adanya.
    """

    ARCH_KEYS = ("n_hidden_layers", "hidden_1", "hidden_2")

    def __init__(
        self,
        search_space,
        model_factory,
        trainer_factory,
        input_size,
        max_grid_trials=50000,
        seed=42,
        enforce_funnel=True,
        trainer_param_map=None,
        scoring="mae",
        verbose=True,
        k_folds=5,
        feature_columns=None,
        encoding_cols=None,
        cv_evaluator=None,
        n_jobs=1,
    ):
        if scoring != "mae":
            raise ValueError("Implementasi ini hanya mendukung scoring='mae'")

        self.search_space = search_space
        self.model_factory = model_factory
        self.trainer_factory = trainer_factory
        self.cv_evaluator = cv_evaluator
        self.input_size = input_size
        self.max_grid_trials = max_grid_trials
        self.seed = seed
        self.enforce_funnel = enforce_funnel  # hidden_2 <= hidden_1 (2 layer)
        self.trainer_param_map = trainer_param_map or {}
        self.scoring = scoring
        self.verbose = verbose
        self.k_folds = k_folds
        self.feature_columns = list(
            range(input_size) if feature_columns is None else feature_columns
        )
        self.encoding_cols = (
            set() if encoding_cols is None else set(encoding_cols)
        )
        self.n_jobs = n_jobs

        self.results = []
        self.best_params = None
        self.best_score = float("inf")
        self.best_model = None

    # ------------------------------------------------------------------
    # Pembangkitan kombinasi
    # ------------------------------------------------------------------
    def _normalize(self, params):
        """Jika hanya 1 hidden layer, hidden_2 tidak relevan -> None."""
        params = dict(params)
        if params.get("n_hidden_layers", 2) == 1:
            params["hidden_2"] = None
        return params

    def _is_valid(self, params):
        # Constraint "funnel" (hidden_2 <= hidden_1) hanya untuk 2 layer.
        if (
            self.enforce_funnel
            and params.get("n_hidden_layers", 2) == 2
            and "hidden_1" in params
            and "hidden_2" in params
        ):
            return params["hidden_2"] <= params["hidden_1"]
        return True

    def _effective_size(self):
        """Jumlah kombinasi unik (setelah normalisasi & constraint)."""
        space = self.search_space
        other = 1
        for key, values in space.items():
            if key not in self.ARCH_KEYS:
                other *= len(values)

        layer_options = space.get("n_hidden_layers", [2])
        h1_values = space["hidden_1"]
        h2_values = space["hidden_2"]

        arch = 0
        if 1 in layer_options:
            arch += len(h1_values)
        if 2 in layer_options:
            if self.enforce_funnel:
                arch += sum(1 for a in h1_values for b in h2_values if b <= a)
            else:
                arch += len(h1_values) * len(h2_values)
        return arch * other

    def _generate_combinations(self):
        total = self._effective_size()
        if total > self.max_grid_trials:
            raise ValueError(
                f"Full grid = {total} kombinasi (> max_grid_trials="
                f"{self.max_grid_trials}). Harap perkecil search space."
            )

        keys = list(self.search_space.keys())
        values = [self.search_space[k] for k in keys]
        seen = set()

        for combo in product(*values):
            params = dict(zip(keys, combo))
            if not self._is_valid(params):
                continue
            params = self._normalize(params)
            key = tuple(params[k] for k in keys)
            if key in seen:
                continue
            seen.add(key)
            yield params

    # ------------------------------------------------------------------
    # Pencarian
    # ------------------------------------------------------------------
    def _split_params(self, params):
        n_layers = params.get("n_hidden_layers", 2)
        hidden_layers = [params["hidden_1"]]
        if n_layers == 2:
            hidden_layers.append(params["hidden_2"])

        trainer_params = {}
        for key, value in params.items():
            if key in self.ARCH_KEYS:
                continue
            trainer_params[self.trainer_param_map.get(key, key)] = value
        return hidden_layers, trainer_params

    def _cross_validate(self, hidden_layers, trainer_params, X, y):
        if self.cv_evaluator is not None:
            return self.cv_evaluator(hidden_layers, trainer_params)

        kfold = KFoldCrossValidation(
            k=self.k_folds,
            shuffle=True,
            random_state=self.seed,
        )
        fold_results = kfold.evaluate(
            X=X,
            y=y,
            model_factory=self.model_factory,
            trainer_factory=self.trainer_factory,
            model_params={
                "input_size": self.input_size,
                "hidden_layers": hidden_layers,
            },
            trainer_params=trainer_params,
            feature_columns=self.feature_columns,
            encoding_cols=self.encoding_cols,
            seed=self.seed,
            verbose=False,
        )
        return {
            "mae": [float(row["mae"]) for row in fold_results],
            "rmse": [float(row["rmse"]) for row in fold_results],
            "mape": [float(row["mape"]) for row in fold_results],
            "r2": [float(row["r2"]) for row in fold_results],
            "best_epoch": [int(row["best_epoch"]) for row in fold_results],
        }

    def _evaluate_single(self, trial, params, X, y):
        """Evaluasi satu kombinasi hyperparameter (untuk parallelisasi)."""
        import threading
        thread_id = threading.get_ident()
        if self.verbose:
            print(f"[Trial {trial}] Starting on thread {thread_id}")
        
        hidden_layers, trainer_params = self._split_params(params)

        try:
            cv_results = self._cross_validate(
                hidden_layers=hidden_layers,
                trainer_params=trainer_params,
                X=X,
                y=y,
            )
            
            mae = float(np.mean(cv_results["mae"]))
            mae_std = float(np.std(cv_results["mae"], ddof=1)) if len(cv_results["mae"]) > 1 else 0.0
            
            rmse = float(np.mean(cv_results["rmse"]))
            rmse_std = float(np.std(cv_results["rmse"], ddof=1)) if len(cv_results["rmse"]) > 1 else 0.0
            
            mape = float(np.mean(cv_results["mape"]))
            mape_std = float(np.std(cv_results["mape"], ddof=1)) if len(cv_results["mape"]) > 1 else 0.0
            
            r2 = float(np.mean(cv_results["r2"]))
            r2_std = float(np.std(cv_results["r2"], ddof=1)) if len(cv_results["r2"]) > 1 else 0.0
            
            best_epoch = int(round(np.mean(cv_results["best_epoch"])))
            status = "ok"
        except Exception as exc:
            mae = float("inf")
            mae_std = float("nan")
            rmse = float("inf")
            rmse_std = float("nan")
            mape = float("inf")
            mape_std = float("nan")
            r2 = float("-inf")
            r2_std = float("nan")
            best_epoch = None
            cv_results = {"mae": [], "rmse": [], "mape": [], "r2": [], "best_epoch": []}
            status = f"gagal: {type(exc).__name__}: {exc}"

        if not math.isfinite(mae):
            mae = float("inf")
            if status == "ok":
                status = "gagal: MAE NaN/inf (training diverge)"

        if self.verbose:
            print(f"[Trial {trial}] Finished on thread {thread_id}")

        return {
            "trial": trial,
            "params": deepcopy(params),
            "hidden_layers": hidden_layers,
            "mae": mae,
            "mae_std": mae_std,
            "rmse": rmse,
            "rmse_std": rmse_std,
            "mape": mape,
            "mape_std": mape_std,
            "r2": r2,
            "r2_std": r2_std,
            "fold_maes": cv_results["mae"],
            "fold_rmses": cv_results["rmse"],
            "fold_mapes": cv_results["mape"],
            "fold_r2s": cv_results["r2"],
            "best_epoch": best_epoch,
            "status": status,
        }

    def fit(self, X=None, y=None):
        self.results = []
        self.best_params = None
        self.best_score = float("inf")
        self.best_model = None

        combos = list(self._generate_combinations())
        n_total = len(combos)

        if self.verbose:
            print(
                f"Mode=Grid Search | total kombinasi={n_total} | "
                f"ukuran search space efektif={self._effective_size()} | "
                f"{self.k_folds}-fold CV | n_jobs={self.n_jobs}"
            )

        if self.n_jobs > 1:
            # Paralel execution (threads untuk hindari pickle issue dengan nested functions)
            completed = 0
            with ThreadPoolExecutor(max_workers=self.n_jobs) as executor:
                futures = {
                    executor.submit(self._evaluate_single, trial, params, X, y): trial
                    for trial, params in enumerate(combos, start=1)
                }
                
                for future in as_completed(futures):
                    result = future.result()
                    self.results.append(result)
                    
                    if self.verbose:
                        completed += 1
                        print(
                            f"[{completed}/{n_total}] CV MAE={result['mae']:.6f}±{result['mae_std']:.6f} | "
                            f"RMSE={result['rmse']:.6f}±{result['rmse_std']:.6f} | "
                            f"MAPE={result['mape']:.4f}%±{result['mape_std']:.4f}% | "
                            f"R²={result['r2']:.6f}±{result['r2_std']:.6f} | "
                            f"hidden_layers={result['hidden_layers']} | "
                            f"best_epoch={result['best_epoch']} | {result['params']} | {result['status']}"
                        )
                    
                    if result["mae"] < self.best_score:
                        self.best_score = result["mae"]
                        self.best_params = deepcopy(result["params"])
        else:
            # Sequential execution (original)
            for trial, params in enumerate(combos, start=1):
                result = self._evaluate_single(trial, params, X, y)
                self.results.append(result)

                if self.verbose:
                    print(
                        f"[{trial}/{n_total}] CV MAE={result['mae']:.6f}±{result['mae_std']:.6f} | "
                        f"RMSE={result['rmse']:.6f}±{result['rmse_std']:.6f} | "
                        f"MAPE={result['mape']:.4f}%±{result['mape_std']:.4f}% | "
                        f"R²={result['r2']:.6f}±{result['r2_std']:.6f} | "
                        f"hidden_layers={result['hidden_layers']} | "
                        f"best_epoch={result['best_epoch']} | {result['params']} | {result['status']}"
                    )

                if result["mae"] < self.best_score:
                    self.best_score = result["mae"]
                    self.best_params = deepcopy(result["params"])

        return self

    # ------------------------------------------------------------------
    # Utilitas
    # ------------------------------------------------------------------
    def get_results(self, top_k=None):
        ranked = sorted(self.results, key=lambda row: row["mae"])
        return ranked[:top_k] if top_k else ranked

    def summarize_by_depth(self):
        """Ringkasan MAE terbaik & rata-rata untuk 1 vs 2 hidden layer."""
        summary = {}
        for n in sorted({r["params"].get("n_hidden_layers", 2) for r in self.results}):
            scores = [
                r["mae"]
                for r in self.results
                if r["params"].get("n_hidden_layers", 2) == n and math.isfinite(r["mae"])
            ]
            if scores:
                summary[n] = {
                    "n_trials": len(scores),
                    "best_mae": min(scores),
                    "mean_mae": float(np.mean(scores)),
                    "std_mae": float(np.std(scores)),
                }
        return summary

    def save_results(self, path="grid_search_results.csv"):
        ranked = self.get_results()
        if not ranked:
            return
        param_keys = list(self.search_space.keys())
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["rank", "trial", "mae", "mae_std", "rmse", "rmse_std", 
                 "mape", "mape_std", "r2", "r2_std", "best_epoch", "status"]
                + param_keys
            )
            for rank, row in enumerate(ranked, start=1):
                writer.writerow(
                    [
                        rank,
                        row["trial"],
                        row["mae"],
                        row["mae_std"],
                        row["rmse"],
                        row["rmse_std"],
                        row["mape"],
                        row["mape_std"],
                        row["r2"],
                        row["r2_std"],
                        row["best_epoch"],
                        row["status"],
                    ]
                    + [row["params"].get(k) for k in param_keys]
                )


if __name__ == "__main__":
    import argparse
    import json
    import sys
    import os

    # Add parent directory to path
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from core.config.config import configs
    from preprocessing.preprocess import preprocess
    from feature_extraction.feature_extraction import extractor
    from core.losses.mse import MSE
    from training.trainer import Trainer
    from utils.helper import create_model

    parser = argparse.ArgumentParser(description="Grid Search Hyperparameter Tuning")
    parser.add_argument("--capacity", type=str, default="900", choices=["900", "1300", "2200"],
                        help="Capacity VA (default: 900)")
    parser.add_argument("--scenario", type=str, default=None,
                        choices=["S1_watt_all", "S2_watt_fs", "S3_ordinal_all", "S4_ordinal_fs"],
                        help="Skenario uji (S1..S4); bila diisi, memakai pipeline skenario")
    parser.add_argument("--all-scenarios", action="store_true",
                        help="Jalankan grid search untuk keempat skenario")
    parser.add_argument("--refit", action="store_true",
                        help="Refit model skenario dengan hyperparameter terbaik")
    parser.add_argument("--folds", type=int, default=5,
                        help="Number of cross-validation folds (default: 5)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output CSV file (default: grid_search_results.csv atau folder skenario)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--epochs", type=int, default=1000,
                        help="Maksimum epoch per training (default: 1000)")
    parser.add_argument("--n-jobs", type=int, default=1,
                        help="Number of parallel jobs (default: 1, sequential)")

    args = parser.parse_args()

    if args.scenario or args.all_scenarios:
        from run_scenarios import (
            SCENARIO_ORDER, evaluate_hyperparams, run_experiment,
        )
        from core.config.config import FEATURE_SETS, SCENARIOS

        scenarios = SCENARIO_ORDER if args.all_scenarios else [args.scenario]

        for scenario in scenarios:
            feature_set = SCENARIOS[scenario]["feature_set"]
            input_size = len(FEATURE_SETS[feature_set])
            out_dir = os.path.join("results", f"prabayar_{args.capacity}", scenario)
            os.makedirs(out_dir, exist_ok=True)
            output = args.output or os.path.join(
                out_dir, "hyperparam_grid_search.csv"
            )

            def evaluator(hidden_layers, trainer_params,
                          _capacity=args.capacity, _scenario=scenario):
                return evaluate_hyperparams(
                    _capacity, _scenario, hidden_layers, trainer_params,
                    k_folds=args.folds, seed=args.seed, epochs=args.epochs,
                )

            print("=" * 70)
            print(f"GRID SEARCH | {args.capacity} VA | {scenario}")
            print("=" * 70)

            grid_search = GridSearch(
                search_space=SEARCH_SPACE,
                model_factory=None,
                trainer_factory=None,
                input_size=input_size,
                seed=args.seed,
                enforce_funnel=True,
                trainer_param_map={"l2": "l2_lambda"},
                scoring="mae",
                verbose=True,
                k_folds=args.folds,
                cv_evaluator=evaluator,
                n_jobs=args.n_jobs,
            )
            grid_search.fit()

            print(f"Best CV MAE: {grid_search.best_score:.4f}")
            print(f"Best params: {grid_search.best_params}")

            grid_search.save_results(output)
            best_result = grid_search.get_results(top_k=1)[0]
            best_path = os.path.splitext(output)[0] + "_best_params.json"
            with open(best_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "golongan": args.capacity,
                        "scenario": scenario,
                        "params": grid_search.best_params,
                        "hidden_layers": best_result["hidden_layers"],
                        "cv_mae": grid_search.best_score,
                    },
                    f,
                    indent=2,
                )
            print(f"Results saved to: {output}")
            print(f"Best params saved to: {best_path}")

            if args.refit:
                print("Refit skenario dengan hyperparameter terbaik...")
                run_experiment(
                    args.capacity, scenario,
                    k_folds=args.folds, seed=args.seed,
                    epochs=args.epochs,
                    hyperparams=grid_search.best_params,
                )

        sys.exit(0)

    if args.output is None:
        args.output = "grid_search_results.csv"

    print(f"{'='*60}")
    print(f"GRID SEARCH HYPERPARAMETER TUNING")
    print(f"{'='*60}")
    print(f"Capacity: {args.capacity} VA")
    print(f"Mode: Full Grid Search ({args.folds}-fold CV)")
    print(f"Output: {args.output}")
    print(f"{'='*60}\n")

    cfg = configs["models_config"][args.capacity]

    # Load and preprocess data
    print("[1/3] Loading and preprocessing data...")
    dataset_path = cfg["dataset_path"]
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found: {dataset_path}")
        sys.exit(1)

    rows = preprocess(dataset_path)
    x_data, y_data, feature_columns, target_col = extractor(rows, args.capacity)

    print(f"   Features: {len(feature_columns)}")
    print(f"   Samples: {len(x_data)}")

    # Data mentah; scaling dilakukan per fold di dalam cross-validation.
    print("[2/3] Preparing raw data for cross-validation...")
    X = np.array(x_data, dtype=np.float32)
    y = np.array(y_data, dtype=np.float32).reshape(-1, 1)
    encoding_cols = set(configs["preprocessing"]["no_scaling_cols"])
    input_size = len(feature_columns)

    # Define factories
    def model_factory(input_size, hidden_layers):
        layer_sizes = [input_size] + hidden_layers + [1]
        return create_model(args.capacity, layer_sizes)

    def trainer_factory(
        learning_rate,
        batch_size,
        l2_lambda,
        patience,
        clip_value,
    ):
        # Hyperparameter yang tidak dituning mengikuti konfigurasi train.py.
        cfg_train = {
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "l2_lambda": l2_lambda,
            "patience": patience,
            "min_delta": cfg["min_delta"],
            "clip_value": clip_value,
        }

        class CVTrainer:
            def fit(self, model, X_train, y_train, X_val, y_val):
                history, early_stopping = Trainer._train_fold(
                    model=model,
                    loss=MSE(),
                    x_train_np=X_train,
                    y_train_np=y_train,
                    x_val_np=X_val,
                    y_val_np=y_val,
                    cfg=cfg_train,
                    epochs=1000,
                    verbose=False,
                )
                return model, history, early_stopping.best_epoch

        return CVTrainer()

    # Run grid search
    print(f"[3/3] Running full grid search ({args.folds}-fold CV)...\n")

    grid_search = GridSearch(
        search_space=SEARCH_SPACE,
        model_factory=model_factory,
        trainer_factory=trainer_factory,
        input_size=input_size,
        seed=args.seed,
        enforce_funnel=True,
        trainer_param_map={"l2": "l2_lambda"},
        scoring="mae",
        verbose=True,
        k_folds=args.folds,
        feature_columns=feature_columns,
        encoding_cols=encoding_cols,
        n_jobs=args.n_jobs,
    )

    grid_search.fit(X, y)

    # Print results
    print(f"\n{'='*60}")
    print(f"GRID SEARCH RESULTS")
    print(f"{'='*60}")
    print(f"Best CV MAE: {grid_search.best_score:.4f}")
    print(f"Best params: {grid_search.best_params}")

    # Summary by depth
    print(f"\n{'='*60}")
    print(f"SUMMARY BY DEPTH")
    print(f"{'='*60}")
    depth_summary = grid_search.summarize_by_depth()
    for n_layers, stats in depth_summary.items():
        print(f"\n{n_layers} hidden layer(s):")
        print(f"   Trials: {stats['n_trials']}")
        print(f"   Best MAE: {stats['best_mae']:.4f}")
        print(f"   Mean MAE: {stats['mean_mae']:.4f}")
        print(f"   Std MAE: {stats['std_mae']:.4f}")

    # Top 10 results
    print(f"\n{'='*60}")
    print(f"TOP 10 RESULTS")
    print(f"{'='*60}")
    top_10 = grid_search.get_results(top_k=10)
    for rank, result in enumerate(top_10, start=1):
        print(f"\nRank {rank}:")
        print(f"   CV MAE: {result['mae']:.4f} ± {result['mae_std']:.4f}")
        print(f"   Hidden layers: {result['hidden_layers']}")
        print(f"   Params: {result['params']}")
        print(f"   Best epoch (mean): {result['best_epoch']}")

    # Save results
    grid_search.save_results(args.output)
    print(f"\n{'='*60}")
    print(f"Results saved to: {args.output}")
    print(f"{'='*60}")

    # Refit konfigurasi terbaik memakai pipeline train.py agar model dan
    # scaler yang dihasilkan identik dengan pipeline utama.
    if grid_search.best_params:
        best_result = grid_search.get_results(top_k=1)[0]
        best_params_path = os.path.splitext(args.output)[0] + "_best_params.json"
        with open(best_params_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "params": grid_search.best_params,
                    "hidden_layers": best_result["hidden_layers"],
                    "cv_mae": grid_search.best_score,
                },
                f,
                indent=2,
            )
        print(f"Best params saved to: {best_params_path}")

        cfg["hidden_layers"] = best_result["hidden_layers"]
        cfg["learning_rate"] = grid_search.best_params["learning_rate"]
        cfg["batch_size"] = grid_search.best_params["batch_size"]
        cfg["l2_lambda"] = grid_search.best_params["l2"]
        cfg["patience"] = grid_search.best_params["patience"]
        cfg["clip_value"] = grid_search.best_params["clip_value"]

        from train import train_model

        print("Refitting best configuration with train.py pipeline...")
        refit_result = train_model(capacity=args.capacity, verbose=False)
        grid_search.best_model = refit_result["model"]
        print(f"Model and scalers saved to {cfg['model_path']}")
