"""Ridge Regression baseline dengan pipeline identik NN."""
from sklearn.linear_model import Ridge

from baselines.sklearn_cv import run_sklearn_baseline


def train_baseline(capacity, scenario, alpha=1.0, k_folds=5, seed=42):
    """Train Ridge Regression baseline dengan pipeline identik NN.

    Args:
        capacity: "900" | "1300" | "2200"
        scenario: "S1_watt_all" | "S2_watt_fs" | "S3_ordinal_all" | "S4_ordinal_fs"
        alpha: regularisasi L2 (default: 1.0)
        k_folds: jumlah fold CV
        seed: random seed

    Returns:
        dict hasil training + CV summary
    """
    return run_sklearn_baseline(
        capacity=capacity,
        scenario=scenario,
        estimator_factory=lambda: Ridge(alpha=alpha, random_state=seed),
        model_name=f"ridge_regression_alpha{alpha}",
        hyperparams={"alpha": alpha},
        k_folds=k_folds,
        seed=seed,
    )
