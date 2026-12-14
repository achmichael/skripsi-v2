"""
Random Search Hyperparameter Tuning

Module ini melakukan hyperparameter tuning menggunakan random search.
Setiap kombinasi dievaluasi dengan k-fold cross-validation yang sama seperti
pipeline utama (train.py): scaling fitur (MinMax) fit per fold, model baru per
fold, loss MSE, target tidak di-scale, dan metrik dihitung pada skala asli.
"""

import csv
import math
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from experiments.k_fold_cv import KFoldCrossValidation
from experiments.search_space import SEARCH_SPACE


class HyperparameterSampler:
    """
    Random sampler untuk hyperparameter dengan constraint validation.

    Constraint:
    - Jika n_hidden_layers=1, hidden_2 diabaikan (set None)
    - Jika enforce_funnel=True dan n_hidden_layers=2, maka hidden_2 <= hidden_1
    """

    ARCH_KEYS = ("n_hidden_layers", "hidden_1", "hidden_2")

    def __init__(
        self,
        search_space: Dict[str, List],
        enforce_funnel: bool = True,
        seed: int = 42,
    ):
        self.search_space = search_space
        self.enforce_funnel = enforce_funnel
        self.rng = random.Random(seed)

    def sample(self, n_samples: int) -> List[Dict[str, Any]]:
        """Generate n_samples kombinasi hyperparameter unik yang valid."""
        samples = []
        seen = set()
        max_attempts = n_samples * 200
        attempts = 0

        while len(samples) < n_samples and attempts < max_attempts:
            attempts += 1
            params = self._sample_one()

            if not self._is_valid(params):
                continue

            params = self._normalize(params)
            key = self._params_to_hashable(params)

            if key in seen:
                continue

            seen.add(key)
            samples.append(params)

        return samples

    def _sample_one(self) -> Dict[str, Any]:
        """Sample satu kombinasi hyperparameter secara random."""
        return {
            key: self.rng.choice(values)
            for key, values in self.search_space.items()
        }

    def _is_valid(self, params: Dict[str, Any]) -> bool:
        """Validasi constraint funnel architecture."""
        if not self.enforce_funnel:
            return True

        n_layers = params.get("n_hidden_layers", 2)
        if n_layers == 2:
            h1 = params.get("hidden_1")
            h2 = params.get("hidden_2")
            if h1 is not None and h2 is not None:
                return h2 <= h1

        return True

    def _normalize(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize params: jika 1 layer, set hidden_2 = None."""
        params = dict(params)
        if params.get("n_hidden_layers", 2) == 1:
            params["hidden_2"] = None
        return params

    def _params_to_hashable(self, params: Dict[str, Any]) -> Tuple:
        """Convert params dict ke tuple untuk hashing."""
        keys = sorted(self.search_space.keys())
        return tuple(params.get(k) for k in keys)


class RandomSearch:
    """
    Random Search untuk hyperparameter tuning neural network.

    Perankingan berdasarkan rata-rata MAE k-fold cross-validation pada skala
    target asli (target tidak di-scale).
    """

    ARCH_KEYS = ("n_hidden_layers", "hidden_1", "hidden_2")

    def __init__(
        self,
        search_space: Dict[str, List],
        model_factory: Callable,
        trainer_factory: Callable,
        input_size: int,
        n_trials: int = 100,
        seed: int = 42,
        enforce_funnel: bool = True,
        trainer_param_map: Optional[Dict[str, str]] = None,
        verbose: bool = True,
        k_folds: int = 5,
        feature_columns: Optional[List[str]] = None,
        encoding_cols: Optional[List[str]] = None,
        cv_evaluator: Optional[Callable] = None,
        n_jobs: int = 1,
    ):
        self.search_space = search_space
        self.n_trials = n_trials
        self.verbose = verbose
        self.k_folds = k_folds
        self.seed = seed
        self.n_jobs = n_jobs
        self.feature_columns = list(
            range(input_size) if feature_columns is None else feature_columns
        )
        self.encoding_cols = (
            set() if encoding_cols is None else set(encoding_cols)
        )

        self.sampler = HyperparameterSampler(
            search_space=search_space,
            enforce_funnel=enforce_funnel,
            seed=seed,
        )

        self.trainer_param_map = trainer_param_map or {}
        self.model_factory = model_factory
        self.trainer_factory = trainer_factory
        self.input_size = input_size
        self.cv_evaluator = cv_evaluator

        # Results
        self.results: List[Dict[str, Any]] = []
        self.best_params: Optional[Dict[str, Any]] = None
        self.best_score: float = float("inf")
        self.best_model: Any = None

    def fit(
        self,
        X: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
    ) -> "RandomSearch":
        """Jalankan random search dengan k-fold cross-validation."""
        self._reset_results()

        combinations = self.sampler.sample(self.n_trials)
        n_total = len(combinations)

        if self.verbose:
            print(
                f"Random Search | trials={n_total} | "
                f"{self.k_folds}-fold CV | n_jobs={self.n_jobs}"
            )
            print("=" * 70)

        if self.n_jobs > 1:
            completed = 0
            with ThreadPoolExecutor(max_workers=self.n_jobs) as executor:
                futures = {
                    executor.submit(
                        self._evaluate_trial,
                        trial_idx,
                        n_total,
                        params,
                        X,
                        y,
                    ): trial_idx
                    for trial_idx, params in enumerate(combinations, start=1)
                }

                for future in as_completed(futures):
                    result = future.result()
                    self.results.append(result)
                    self._update_best(result)

                    if self.verbose:
                        completed += 1
                        self._print_trial_result(result, completed, n_total)
        else:
            for trial_idx, params in enumerate(combinations, start=1):
                result = self._evaluate_trial(
                    trial_idx=trial_idx,
                    n_total=n_total,
                    params=params,
                    X=X,
                    y=y,
                )
                self.results.append(result)
                self._update_best(result)

                if self.verbose:
                    self._print_trial_result(result, trial_idx, n_total)

        return self

    def _reset_results(self):
        """Reset hasil pencarian."""
        self.results = []
        self.best_params = None
        self.best_score = float("inf")
        self.best_model = None

    def _cross_validate(
        self,
        hidden_layers: List[int],
        trainer_params: Dict[str, Any],
        X: Optional[np.ndarray],
        y: Optional[np.ndarray],
    ) -> Dict[str, List]:
        if self.cv_evaluator is not None:
            cv_results = self.cv_evaluator(hidden_layers, trainer_params)
            if isinstance(cv_results, tuple):
                fold_maes, fold_epochs = cv_results
                return {
                    "mae": fold_maes,
                    "rmse": [float("nan")] * len(fold_maes),
                    "mape": [float("nan")] * len(fold_maes),
                    "r2": [float("nan")] * len(fold_maes),
                    "best_epoch": fold_epochs,
                }
            return cv_results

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

    def _evaluate_trial(
        self,
        trial_idx: int,
        n_total: int,
        params: Dict[str, Any],
        X: Optional[np.ndarray],
        y: Optional[np.ndarray],
    ) -> Dict[str, Any]:
        """Evaluate satu trial dengan k-fold cross-validation."""
        hidden_layers = self._extract_hidden_layers(params)
        trainer_params = self._extract_trainer_params(params)

        try:
            cv_results = self._cross_validate(
                hidden_layers=hidden_layers,
                trainer_params=trainer_params,
                X=X,
                y=y,
            )

            mae = float(np.mean(cv_results["mae"]))
            mae_std = (
                float(np.std(cv_results["mae"], ddof=1))
                if len(cv_results["mae"]) > 1
                else 0.0
            )

            rmse = float(np.mean(cv_results["rmse"]))
            rmse_std = (
                float(np.std(cv_results["rmse"], ddof=1))
                if len(cv_results["rmse"]) > 1
                else 0.0
            )

            mape = float(np.mean(cv_results["mape"]))
            mape_std = (
                float(np.std(cv_results["mape"], ddof=1))
                if len(cv_results["mape"]) > 1
                else 0.0
            )

            r2 = float(np.mean(cv_results["r2"]))
            r2_std = (
                float(np.std(cv_results["r2"], ddof=1))
                if len(cv_results["r2"]) > 1
                else 0.0
            )

            best_epoch = int(round(np.mean(cv_results["best_epoch"])))
            status = "ok"

            if not math.isfinite(mae):
                mae = float("inf")
                status = "failed: MAE NaN/inf (training diverge)"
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
            cv_results = {
                "mae": [],
                "rmse": [],
                "mape": [],
                "r2": [],
                "best_epoch": [],
            }
            status = f"failed: {type(exc).__name__}: {exc}"

        return {
            "trial": trial_idx,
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
            "model": None,
        }

    def _extract_hidden_layers(self, params: Dict[str, Any]) -> List[int]:
        """Extract hidden layer sizes dari params."""
        n_layers = params.get("n_hidden_layers", 2)
        hidden_layers = [params["hidden_1"]]
        if n_layers == 2:
            hidden_layers.append(params["hidden_2"])
        return hidden_layers

    def _extract_trainer_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Extract trainer parameters dari params dengan mapping."""
        trainer_params = {}

        for key, value in params.items():
            if key in self.ARCH_KEYS:
                continue
            mapped_key = self.trainer_param_map.get(key, key)
            trainer_params[mapped_key] = value

        return trainer_params

    def _update_best(self, result: Dict[str, Any]):
        """Update best result jika lebih baik."""
        mae = result["mae"]
        if mae < self.best_score:
            self.best_score = mae
            self.best_params = deepcopy(result["params"])
            self.best_model = result["model"]

    def _print_trial_result(
        self, result: Dict[str, Any], trial_idx: int, n_total: int
    ):
        """Print hasil satu trial."""
        print(
            f"[{trial_idx}/{n_total}] "
            f"CV MAE={result['mae']:.6f}±{result['mae_std']:.6f} | "
            f"RMSE={result['rmse']:.6f}±{result['rmse_std']:.6f} | "
            f"MAPE={result['mape']:.4f}%±{result['mape_std']:.4f}% | "
            f"R²={result['r2']:.6f}±{result['r2_std']:.6f} | "
            f"hidden_layers={result['hidden_layers']} | "
            f"best_epoch={result['best_epoch']} | "
            f"{result['params']} | {result['status']}"
        )

    def get_results(self, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """Dapatkan hasil yang sudah diranking berdasarkan MAE (ascending)."""
        ranked = sorted(self.results, key=lambda r: r["mae"])
        return ranked[:top_k] if top_k else ranked

    def summarize_by_depth(self) -> Dict[int, Dict[str, Any]]:
        """Ringkasan statistik MAE berdasarkan jumlah hidden layer."""
        summary = {}

        for n_layers in sorted(
            {r["params"]["n_hidden_layers"] for r in self.results}
        ):
            scores = [
                r["mae"]
                for r in self.results
                if r["params"]["n_hidden_layers"] == n_layers
                and math.isfinite(r["mae"])
            ]

            if scores:
                summary[n_layers] = {
                    "n_trials": len(scores),
                    "best_mae": min(scores),
                    "mean_mae": float(np.mean(scores)),
                    "std_mae": float(np.std(scores)),
                }

        return summary

    def save_results(self, path: str = "random_search_results.csv"):
        """Save hasil ke CSV file."""
        ranked = self.get_results()
        if not ranked:
            print("No results to save.")
            return

        param_keys = list(self.search_space.keys())

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)

            header = (
                [
                    "rank",
                    "trial",
                    "mae",
                    "mae_std",
                    "rmse",
                    "rmse_std",
                    "mape",
                    "mape_std",
                    "r2",
                    "r2_std",
                    "best_epoch",
                    "status",
                ]
                + param_keys
            )
            writer.writerow(header)

            for rank, result in enumerate(ranked, start=1):
                row = [
                    rank,
                    result["trial"],
                    result["mae"],
                    result["mae_std"],
                    result["rmse"],
                    result["rmse_std"],
                    result["mape"],
                    result["mape_std"],
                    result["r2"],
                    result["r2_std"],
                    result["best_epoch"],
                    result["status"],
                ]
                row.extend([result["params"].get(k) for k in param_keys])
                writer.writerow(row)


def main():
    """Entry point untuk command line interface."""
    import argparse
    import json
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from core.config.config import configs
    from core.losses.mse import MSE
    from feature_extraction.feature_extraction import extractor
    from preprocessing.preprocess import preprocess
    from training.trainer import Trainer
    from utils.helper import create_model

    parser = argparse.ArgumentParser(
        description="Random Search Hyperparameter Tuning"
    )
    parser.add_argument(
        "--capacity",
        type=str,
        default="900",
        choices=["900", "1300", "2200"],
        help="Capacity VA (default: 900)",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default=None,
        choices=["S1_watt_all", "S2_watt_fs", "S3_ordinal_all", "S4_ordinal_fs"],
        help="Skenario uji (S1..S4); bila diisi, memakai pipeline skenario",
    )
    parser.add_argument(
        "--all-scenarios",
        action="store_true",
        help="Jalankan random search untuk keempat skenario",
    )
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Refit model skenario dengan hyperparameter terbaik",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=150,
        help="Number of trials (default: 150)",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Number of cross-validation folds (default: 5)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV file (default: random_search_results.csv atau folder skenario)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1000,
        help="Maksimum epoch per training (default: 1000)",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Number of parallel jobs (default: 1, sequential)",
    )

    args = parser.parse_args()

    if args.scenario or args.all_scenarios:
        from core.config.config import FEATURE_SETS, SCENARIOS
        from run_scenarios import (
            SCENARIO_ORDER,
            evaluate_hyperparams,
            run_experiment,
        )

        scenarios = SCENARIO_ORDER if args.all_scenarios else [args.scenario]

        for scenario in scenarios:
            feature_set = SCENARIOS[scenario]["feature_set"]
            input_size = len(FEATURE_SETS[feature_set])
            out_dir = os.path.join("results", f"prabayar_{args.capacity}", scenario)
            os.makedirs(out_dir, exist_ok=True)
            output = args.output or os.path.join(
                out_dir, "hyperparam_random_search.csv"
            )

            def evaluator(
                hidden_layers,
                trainer_params,
                _capacity=args.capacity,
                _scenario=scenario,
            ):
                return evaluate_hyperparams(
                    _capacity,
                    _scenario,
                    hidden_layers,
                    trainer_params,
                    k_folds=args.folds,
                    seed=args.seed,
                    epochs=args.epochs,
                )

            print("=" * 70)
            print(f"RANDOM SEARCH | {args.capacity} VA | {scenario}")
            print("=" * 70)

            random_search = RandomSearch(
                search_space=SEARCH_SPACE,
                model_factory=None,
                trainer_factory=None,
                input_size=input_size,
                n_trials=args.trials,
                seed=args.seed,
                enforce_funnel=True,
                trainer_param_map={"l2": "l2_lambda"},
                verbose=True,
                k_folds=args.folds,
                cv_evaluator=evaluator,
                n_jobs=args.n_jobs,
            )
            random_search.fit()

            print(f"Best CV MAE: {random_search.best_score:.4f}")
            print(f"Best params: {random_search.best_params}")

            random_search.save_results(output)
            best_result = random_search.get_results(top_k=1)[0]
            best_path = os.path.splitext(output)[0] + "_best_params.json"
            with open(best_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "golongan": args.capacity,
                        "scenario": scenario,
                        "params": random_search.best_params,
                        "hidden_layers": best_result["hidden_layers"],
                        "cv_mae": random_search.best_score,
                    },
                    f,
                    indent=2,
                )
            print(f"Results saved to: {output}")
            print(f"Best params saved to: {best_path}")

            if args.refit:
                print("Refit skenario dengan hyperparameter terbaik...")
                run_experiment(
                    args.capacity,
                    scenario,
                    k_folds=args.folds,
                    seed=args.seed,
                    epochs=args.epochs,
                    hyperparams=random_search.best_params,
                )

        sys.exit(0)

    if args.output is None:
        args.output = "random_search_results.csv"

    print("=" * 70)
    print("RANDOM SEARCH HYPERPARAMETER TUNING")
    print("=" * 70)
    print(f"Capacity: {args.capacity} VA")
    print(f"Trials: {args.trials}")
    print(f"Cross-validation: {args.folds}-fold")
    print(f"Output: {args.output}")
    print(f"Seed: {args.seed}")
    print("=" * 70)
    print()

    cfg = configs["models_config"][args.capacity]

    print("[1/3] Loading and preprocessing data...")
    dataset_path = cfg["dataset_path"]
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found: {dataset_path}")
        sys.exit(1)

    rows = preprocess(dataset_path)
    x_data, y_data, feature_columns, target_col = extractor(rows, args.capacity)

    print(f"   Features: {len(feature_columns)}")
    print(f"   Samples: {len(x_data)}")

    print("[2/3] Preparing raw data for cross-validation...")
    X = np.array(x_data, dtype=np.float32)
    y = np.array(y_data, dtype=np.float32).reshape(-1, 1)
    encoding_cols = set(configs["preprocessing"]["no_scaling_cols"])

    input_size = len(feature_columns)

    def model_factory(input_size: int, hidden_layers: List[int]):
        """Create model sesuai kapasitas, sama seperti train.py."""
        layer_sizes = [input_size] + hidden_layers + [1]
        return create_model(args.capacity, layer_sizes)

    def trainer_factory(
        learning_rate,
        batch_size,
        l2_lambda,
        patience,
        clip_value,
    ):
        """Create trainer dengan hyperparameter tertentu."""
        cfg_train = {
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "l2_lambda": l2_lambda,
            "patience": patience,
            "min_delta": cfg["min_delta"],
            "clip_value": clip_value,
        }

        class CVTrainer:
            """Trainer wrapper yang memakai logika Trainer._train_fold."""

            def fit(self, model, X_train, y_train, X_val, y_val):
                history, early_stopping = Trainer._train_fold(
                    model=model,
                    loss=MSE(),
                    x_train_np=X_train,
                    y_train_np=y_train,
                    x_val_np=X_val,
                    y_val_np=y_val,
                    cfg=cfg_train,
                    epochs=args.epochs,
                    verbose=False,
                )
                return model, history, early_stopping.best_epoch

        return CVTrainer()

    print(f"[3/3] Running random search ({args.folds}-fold CV)...")
    print()

    random_search = RandomSearch(
        search_space=SEARCH_SPACE,
        model_factory=model_factory,
        trainer_factory=trainer_factory,
        input_size=input_size,
        n_trials=args.trials,
        seed=args.seed,
        enforce_funnel=True,
        trainer_param_map={"l2": "l2_lambda"},
        verbose=True,
        k_folds=args.folds,
        feature_columns=feature_columns,
        encoding_cols=encoding_cols,
        n_jobs=args.n_jobs,
    )

    random_search.fit(X, y)

    print()
    print("=" * 70)
    print("RANDOM SEARCH RESULTS")
    print("=" * 70)
    print(f"Best CV MAE: {random_search.best_score:.4f}")
    print(f"Best params: {random_search.best_params}")

    print()
    print("=" * 70)
    print("SUMMARY BY DEPTH")
    print("=" * 70)
    depth_summary = random_search.summarize_by_depth()
    for n_layers, stats in depth_summary.items():
        print(f"\n{n_layers} hidden layer(s):")
        print(f"   Trials: {stats['n_trials']}")
        print(f"   Best MAE: {stats['best_mae']:.4f}")
        print(f"   Mean MAE: {stats['mean_mae']:.4f}")
        print(f"   Std MAE: {stats['std_mae']:.4f}")

    print()
    print("=" * 70)
    print("TOP 10 RESULTS")
    print("=" * 70)
    top_10 = random_search.get_results(top_k=10)
    for rank, result in enumerate(top_10, start=1):
        print(f"\nRank {rank}:")
        print(f"   CV MAE: {result['mae']:.4f} ± {result['mae_std']:.4f}")
        print(f"   CV RMSE: {result['rmse']:.4f} ± {result['rmse_std']:.4f}")
        print(f"   CV MAPE: {result['mape']:.2f}% ± {result['mape_std']:.2f}%")
        print(f"   CV R²: {result['r2']:.4f} ± {result['r2_std']:.4f}")
        print(f"   Hidden layers: {result['hidden_layers']}")
        print(f"   Best epoch (mean): {result['best_epoch']}")
        print(f"   Params: {result['params']}")

    random_search.save_results(args.output)
    print()
    print("=" * 70)
    print(f"Results saved to: {args.output}")
    print("=" * 70)

    if random_search.best_params:
        best_result = random_search.get_results(top_k=1)[0]
        best_params_path = os.path.splitext(args.output)[0] + "_best_params.json"
        with open(best_params_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "params": random_search.best_params,
                    "hidden_layers": best_result["hidden_layers"],
                    "cv_mae": random_search.best_score,
                },
                f,
                indent=2,
            )
        print(f"Best params saved to: {best_params_path}")

        cfg["hidden_layers"] = best_result["hidden_layers"]
        cfg["learning_rate"] = random_search.best_params["learning_rate"]
        cfg["batch_size"] = random_search.best_params["batch_size"]
        cfg["l2_lambda"] = random_search.best_params["l2"]
        cfg["patience"] = random_search.best_params["patience"]
        cfg["clip_value"] = random_search.best_params["clip_value"]

        from train import train_model

        print("Refitting best configuration with train.py pipeline...")
        refit_result = train_model(capacity=args.capacity, verbose=False)
        random_search.best_model = refit_result["model"]
        print(f"Model and scalers saved to {cfg['model_path']}")


if __name__ == "__main__":
    main()
