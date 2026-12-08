# Shared hyperparameter search space for grid_search.py and random_search.py.
# Nilai sengaja dibuat cukup kasar agar full grid search tetap feasible pada
# dataset kecil ini; perluas kandidat jika kapasitas komputasi mencukupi.

SEARCH_SPACE = {
    # Arsitektur
    "n_hidden_layers": [1, 2],
    "hidden_1": [8, 16, 32, 64, 128],
    "hidden_2": [4, 8, 16, 32, 64],      # hanya dipakai jika n_hidden_layers == 2
    # Optimasi
    "learning_rate": [5e-4, 1e-3, 5e-3, 1e-2, 2e-2, 5e-2],
    "batch_size": [4, 8, 16, 32],
    # Regularisasi
    "l2": [0.0, 1e-4, 1e-3, 5e-3, 1e-2],
    # Early stopping
    "patience": [20, 50, 100],
    # Gradient clipping
    "clip_value": [0.5, 1.0, 5.0, 10.0],
}
