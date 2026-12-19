"""Support Vector Regression baseline dengan pipeline identik NN."""
from sklearn.svm import SVR

from baselines.sklearn_cv import run_sklearn_baseline


def train_svr_baseline(
    capacity,
    scenario,
    C=1.0,
    epsilon=0.1,
    gamma="scale",
    kernel="rbf",
    k_folds=5,
    seed=42,
):
    """Train SVR baseline dengan pipeline CV identik NN.

    Args:
        capacity: "900" | "1300" | "2200"
        scenario: "S1_watt_all" | "S2_watt_fs" | "S3_ordinal_all" | "S4_ordinal_fs"
        C: parameter regularisasi SVR
        epsilon: lebar tube epsilon-SVR (satuan hari)
        gamma: kernel coefficient ("scale", "auto", atau float)
        kernel: jenis kernel SVR (default "rbf")
        k_folds: jumlah fold CV
        seed: random seed

    Returns:
        dict hasil training + CV summary
    """
    model_name = f"svr_{kernel}_C{C}_eps{epsilon}_gamma{gamma}"
    return run_sklearn_baseline(
        capacity=capacity,
        scenario=scenario,
        estimator_factory=lambda: SVR(
            C=C,
            epsilon=epsilon,
            gamma=gamma,
            kernel=kernel,
        ),
        model_name=model_name,
        hyperparams={
            "C": C,
            "epsilon": epsilon,
            "gamma": gamma,
            "kernel": kernel,
        },
        k_folds=k_folds,
        seed=seed,
    )
