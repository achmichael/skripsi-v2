# Shared hyperparameter search space for grid_search.py and random_search.py.
# Nilai sengaja dibuat cukup kasar agar full grid search tetap feasible pada
# dataset kecil ini; perluas kandidat jika kapasitas komputasi mencukupi.

SEARCH_SPACE = {
    # Arsitektur
    "n_hidden_layers": [1, 2],
    "hidden_1": [16, 32, 64],
    "hidden_2": [8, 16, 32],
    # Optimasi
    "learning_rate": [1e-3, 5e-3, 5e-2],
    "batch_size": [8, 32],
    # Regularisasi
    "l2": [0.0, 1e-3],
    # Early stopping
    "patience": [20, 50],
    # Gradient clipping
    "clip_value": [1.0, 10.0],
}
