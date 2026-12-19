import os

import numpy as np
import matplotlib.pyplot as plt

class KFoldCrossValidation:
    MAPE_MIN_ABS_TARGET = 1e-6

    def __init__(
        self,
        k=5,
        shuffle=True,
        random_state=42
    ):
        if k < 2:
            raise ValueError("k fold minimal harus 2")

        self.k = k
        self.shuffle=shuffle
        self.random_state = random_state

        self.fold_results = []

    def split(self, n_samples):
        """
            Menghasilkan pasangan index (train_indices, val indices) untuk setiap fold
        """
        if n_samples < self.k:
            raise ValueError("Jumlah sampel harus >= jumlah fold")

        indices = np.arange(n_samples)

        if self.shuffle:
            rng = np.random.default_rng(self.random_state)
            rng.shuffle(indices)

        folds = np.array_split(indices, self.k)

        for idx in range(self.k):
            val_indices = folds[idx]

            # menggabungkan seluruh data kecuali yang sedang dipakai sebagai validation set
            train_indices = np.concatenate([
                folds[i]
                for i in range(self.k)
                if i != idx
            ])

            yield train_indices, val_indices

    @staticmethod
    def calculate_metrics(y_true, y_pred):
        # convert both variable to numpy array one dimension
        y_true = np.asarray(y_true).reshape(-1)
        y_pred = np.asarray(y_pred).reshape(-1)

        if y_true.shape != y_pred.shape:
            raise ValueError("Dimensi y_true dan y_pred tidak sama")

        errors = y_true - y_pred

        mae = np.mean(np.abs(errors))

        rmse = np.sqrt(np.mean(errors ** 2))

        # Nilai target mendekati nol membuat MAPE meledak, jadi dikecualikan.
        nonzero = np.abs(y_true) > KFoldCrossValidation.MAPE_MIN_ABS_TARGET
        if np.any(nonzero):
            mape = np.mean(np.abs(errors[nonzero] / y_true[nonzero])) * 100
        else:
            mape = float("nan")

        ss_res = np.sum(errors ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

        # print('y_true', y_true)
        # print('mean y true', np.mean(y_true))
        # print('ss res', ss_res)
        # print('ss_tot', ss_tot)

        if ss_tot == 0:
            r2 = float("nan")
        else:
            r2 = 1 - (ss_res / ss_tot)

        return {
            "mae": float(mae),
            "rmse": float(rmse),
            "mape": float(mape),
            "r2": float(r2),
        }

    def evaluate(
            self,
            X,
            y,
            model_factory,
            trainer_factory,
            model_params,
            trainer_params,
            feature_columns,
            encoding_cols=(),
            seed=None,
            verbose=True,
        ):
            """
            Setiap fold membuat model dan Trainer baru.

            Scaling fitur (MinMax) hanya pada data training fold tersebut,
            lalu diterapkan ke validation fold (tanpa fit ulang). Target tidak
            di-scale dan tidak memakai log transform, sama seperti train.py.

            model_factory:
                Contoh: create_model(capacity, layer_sizes)

            trainer_factory:
                Class Trainer yang menyediakan fit(...).

            feature_columns, encoding_cols:
                Dipakai oleh selective_feature_scaling agar kolom yang
                dikecualikan sama dengan train.py.

            seed:
                Seed dasar. Seed fold = seed + fold_number, di-set sebelum
                inisialisasi bobot model dan sebelum training.

            verbose:
                Jika True, cetak metrik setiap fold.
            """
            from utils.helper import selective_feature_scaling

            X = np.asarray(X)
            y = np.asarray(y)

            if len(X) != len(y):
                raise ValueError(
                    "Jumlah baris X dan y harus sama"
                )

            base_seed = self.random_state if seed is None else seed
            encoding_cols = set(encoding_cols)

            self.fold_results = []

            for fold_number, (train_idx, val_idx) in enumerate(
                self.split(len(X)),
                start=1,
            ):
                X_train = X[train_idx].tolist()
                X_val = X[val_idx].tolist()
                y_train = y[train_idx].reshape(-1).tolist()
                y_val = y[val_idx].reshape(-1).tolist()

                # Fit scaler hanya pada training fold, lalu transform validation.
                X_train_scaled, X_val_scaled, _, x_scaler = (
                    selective_feature_scaling(
                        x_train=X_train,
                        x_val=X_val,
                        x_test=X_val,
                        feature_columns=feature_columns,
                        encoding_cols=encoding_cols,
                    )
                )
                X_train_np = np.asarray(X_train_scaled, dtype=np.float32)
                X_val_np = np.asarray(X_val_scaled, dtype=np.float32)
                y_train_np = np.asarray(y_train, dtype=np.float32).reshape(-1, 1)
                y_val_np = np.asarray(y_val, dtype=np.float32).reshape(-1, 1)

                # Seed sebelum inisialisasi bobot agar reproducible.
                np.random.seed(int(base_seed) + fold_number)

                # Buat model baru agar bobot antarfold tidak terbawa.
                model = model_factory(**model_params)

                # Seed ulang sebelum training agar shuffle mini-batch sama
                # dengan train.py (model dibuat dengan seed 42 di create_model).
                np.random.seed(int(base_seed) + fold_number)
                trainer = trainer_factory(**trainer_params)

                model, history, best_epoch = trainer.fit(
                    model=model,
                    X_train=X_train_np,
                    y_train=y_train_np,
                    X_val=X_val_np,
                    y_val=y_val_np,
                )

                y_pred = model.forward(X_val_np)

                # Target tidak di-scale: metrik langsung pada nilai asli (hari).
                y_val_eval = y_val_np.reshape(-1)
                y_pred_eval = y_pred.reshape(-1)

                metrics = self.calculate_metrics(y_val_eval, y_pred_eval)

                result = {
                    "fold": fold_number,
                    "train_samples": len(train_idx),
                    "validation_samples": len(val_idx),
                    "best_epoch": best_epoch,
                    "history": history,
                    "y_val": y_val_eval,
                    "y_pred": y_pred_eval,
                    "x_scaler": x_scaler,
                    **metrics,
                }

                self.fold_results.append(result)

                if verbose:
                    print(
                        f"Fold {fold_number}: "
                        f"MAE={metrics['mae']:.4f} hari, "
                        f"RMSE={metrics['rmse']:.4f} hari, "
                        f"MAPE={metrics['mape']:.2f}%, "
                        f"R2={metrics['r2']:.4f}"
                    )

            return self.fold_results

    def summary(self):
        if not self.fold_results:
            raise ValueError(
                "Jalankan evaluate() terlebih dahulu"
            )
        metric_names = ["mae", "rmse", "mape", "r2"]
        summary = {}
        for metric in metric_names:
            values = np.array([
                row[metric]
                for row in self.fold_results
            ], dtype=float)
            valid_values = values[np.isfinite(values)]
            summary[metric] = {
                "mean": (
                    float(np.mean(valid_values))
                    if len(valid_values) else float("nan")
                ),
                "std": (
                    float(np.std(valid_values, ddof=1))
                    if len(valid_values) > 1 else float("nan")
                ),
            }
        return summary


def plot_fold_performance(fold_results, capacity, output_dir):
    folds = [result["fold"] for result in fold_results]
    values = np.array(
        [result["mae"] for result in fold_results],
        dtype=float,
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(folds, values, color="#4C72B0", alpha=0.85)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    mean_value = np.nanmean(values)
    ax.axhline(
        mean_value,
        color="#C44E52",
        linestyle="--",
        linewidth=1.5,
        label=f"Mean = {mean_value:.2f} hari",
    )

    ax.set_title(f"Per-Fold MAE - {capacity} VA")
    ax.set_xlabel("Fold")
    ax.set_ylabel("MAE (hari)")
    ax.set_xticks(folds)
    ax.grid(True, axis="y", alpha=0.3)
    ax.margins(y=0.12)
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        os.path.join(output_dir, "performance_per_fold.png"),
        dpi=150,
    )
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    import sys

    # Add parent directory to path
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from preprocessing.preprocess import preprocess
    from feature_extraction.feature_extraction import extractor
    from core.losses.mse import MSE
    from core.config.config import configs
    from training.trainer import Trainer
    from utils.helper import create_model

    parser = argparse.ArgumentParser(description="K-Fold Cross Validation")
    parser.add_argument("--capacity", type=str, default="900", choices=["900", "1300", "2200"],
                        help="Capacity VA (default: 900)")
    parser.add_argument("--k", type=int, default=5,
                        help="Number of folds (default: 5)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--no-shuffle", action="store_true",
                        help="Disable shuffling")

    args = parser.parse_args()

    print(f"{'='*60}")
    print(f"K-FOLD CROSS VALIDATION")
    print(f"{'='*60}")
    print(f"Capacity: {args.capacity} VA")
    print(f"K-Folds: {args.k}")
    print(f"Shuffle: {not args.no_shuffle}")
    print(f"Random Seed: {args.seed}")
    print(f"{'='*60}\n")

    # Load configuration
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

    # Data mentah; scaling dilakukan per fold di dalam evaluate().
    print("[2/3] Preparing raw data...")
    X = np.array(x_data, dtype=np.float32)
    y = np.array(y_data, dtype=np.float32).reshape(-1, 1)
    encoding_cols = set(configs["preprocessing"]["no_scaling_cols"])

    input_size = len(feature_columns)
    hidden_layers = cfg["hidden_layers"]

    print(f"   Input size: {input_size}")
    print(f"   Hidden layers: {hidden_layers}")

    # Define factories
    def model_factory(input_size, hidden_layers):
        layer_sizes = [input_size] + hidden_layers + [1]
        return create_model(args.capacity, layer_sizes)

    def trainer_factory(
            learning_rate,
            batch_size,
            l2_lambda,
            patience,
            min_delta,
            clip_value,
        ):
        class CVTrainer:
            def fit(self, model, X_train, y_train, X_val, y_val):
                cfg_train = {
                    "learning_rate": learning_rate,
                    "batch_size": batch_size,
                    "l2_lambda": l2_lambda,
                    "patience": patience,
                    "min_delta": min_delta,
                    "clip_value": clip_value,
                }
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

    # Model and trainer parameters
    model_params = {
        "input_size": input_size,
        "hidden_layers": hidden_layers
    }

    trainer_params = {
        "learning_rate": cfg["learning_rate"],
        "batch_size": cfg["batch_size"],
        "l2_lambda": cfg["l2_lambda"],
        "patience": cfg["patience"],
        "min_delta": cfg["min_delta"],
        "clip_value": cfg["clip_value"],
    }

    print(f"\nTrainer parameters:")
    for key, value in trainer_params.items():
        print(f"   {key}: {value}")

    # Run K-Fold CV
    print(f"\n[3/3] Running {args.k}-Fold Cross Validation...\n")

    kfold = KFoldCrossValidation(
        k=args.k,
        shuffle=not args.no_shuffle,
        random_state=args.seed
    )

    kfold.evaluate(
        X=X,
        y=y,
        model_factory=model_factory,
        trainer_factory=trainer_factory,
        model_params=model_params,
        trainer_params=trainer_params,
        feature_columns=feature_columns,
        encoding_cols=encoding_cols,
        seed=args.seed,
    )

    output_dir = f"results/kfold_{args.capacity}VA"
    os.makedirs(output_dir, exist_ok=True)

    for result in kfold.fold_results:
        plt.figure(figsize=(8, 5))
        plt.plot(result['history']['train_loss'], label='Train Loss')
        plt.plot(result['history']['val_loss'], label='Validation Loss')
        plt.axvline(result['best_epoch'], color='r', linestyle='--', alpha=0.5, label=f"Best Epoch ({result['best_epoch']})")
        plt.title(f"Fold {result['fold']} - Loss Curve")
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{output_dir}/fold_{result['fold']}.png", dpi=150)
        plt.close()

    plot_fold_performance(kfold.fold_results, args.capacity, output_dir)

    print(f"\nVisualizations saved in: {output_dir}/")

    # Print summary
    print(f"\n{'='*60}")
    print(f"K-FOLD CROSS VALIDATION SUMMARY")
    print(f"{'='*60}")

    summary = kfold.summary()

    print(f"\nMAE:")
    print(f"   Mean: {summary['mae']['mean']:.4f} hari")
    print(f"   Std:  {summary['mae']['std']:.4f} hari")

    print(f"\nRMSE:")
    print(f"   Mean: {summary['rmse']['mean']:.4f} hari")
    print(f"   Std:  {summary['rmse']['std']:.4f} hari")

    print(f"\nMAPE:")
    print(f"   Mean: {summary['mape']['mean']:.2f} %")
    print(f"   Std:  {summary['mape']['std']:.2f} %")

    print(f"\nR²:")
    print(f"   Mean: {summary['r2']['mean']:.4f}")
    print(f"   Std:  {summary['r2']['std']:.4f}")

    print(f"\n{'='*60}")
    print(f"All folds completed successfully!")
    print(f"{'='*60}")
