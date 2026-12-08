# ponytail: hyperparameter config per capacity per scenario from random_search results
# Format: HYPERPARAMETERS[capacity][scenario] = {...}

HYPERPARAMETERS = {
    "900": {
        "S1_watt_all": {
            "hidden_layers": [64, 4],
            "learning_rate": 0.05,
            "batch_size": 16,
            "l2_lambda": 0.0001,
            "patience": 50,
            "clip_value": 5.0,
        },
        "S2_watt_fs": {
            "hidden_layers": [64, 4],
            "learning_rate": 0.05,
            "batch_size": 16,
            "l2_lambda": 0.0001,
            "patience": 50,
            "clip_value": 5.0,
        },
        "S3_ordinal_all": {
            "hidden_layers": [128, 16],
            "learning_rate": 0.02,
            "batch_size": 4,
            "l2_lambda": 0.01,
            "patience": 50,
            "clip_value": 0.5,
        },
        "S4_ordinal_fs": {
            "hidden_layers": [32, 8],
            "learning_rate": 0.05,
            "batch_size": 16,
            "l2_lambda": 0.01,
            "patience": 50,
            "clip_value": 1.0,
        },
    },
    "1300": {
        "S1_watt_all": {
            "hidden_layers": [16, 4],
            "learning_rate": 0.05,
            "batch_size": 4,
            "l2_lambda": 0.0001,
            "patience": 20,
            "clip_value": 5.0,
        },
        "S2_watt_fs": {
            "hidden_layers": [16, 4],
            "learning_rate": 0.05,
            "batch_size": 4,
            "l2_lambda": 0.0001,
            "patience": 20,
            "clip_value": 5.0,
        },
        "S3_ordinal_all": {
            "hidden_layers": [128, 4],
            "learning_rate": 0.02,
            "batch_size": 4,
            "l2_lambda": 0.01,
            "patience": 50,
            "clip_value": 5.0,
        },
        "S4_ordinal_fs": {
            "hidden_layers": [128, 32],
            "learning_rate": 0.05,
            "batch_size": 4,
            "l2_lambda": 0.001,
            "patience": 100,
            "clip_value": 10.0,
        },
    },
    "2200": {
        "S1_watt_all": {
            "hidden_layers": [128, 8],
            "learning_rate": 0.05,
            "batch_size": 4,
            "l2_lambda": 0.0,
            "patience": 100,
            "clip_value": 1.0,
        },
        "S2_watt_fs": {
            "hidden_layers": [128, 8],
            "learning_rate": 0.05,
            "batch_size": 4,
            "l2_lambda": 0.0,
            "patience": 100,
            "clip_value": 1.0,
        },
        "S3_ordinal_all": {
            "hidden_layers": [32, 16],
            "learning_rate": 0.05,
            "batch_size": 4,
            "l2_lambda": 0.0001,
            "patience": 50,
            "clip_value": 10.0,
        },
        "S4_ordinal_fs": {
            "hidden_layers": [32, 16],
            "learning_rate": 0.05,
            "batch_size": 4,
            "l2_lambda": 0.0001,
            "patience": 50,
            "clip_value": 10.0,
        },
    },
}


def get_hyperparameters(capacity: str, scenario: str) -> dict:
    """Get hyperparameters for capacity + scenario."""
    if capacity not in HYPERPARAMETERS:
        raise ValueError(f"Capacity {capacity} not found")
    if scenario not in HYPERPARAMETERS[capacity]:
        raise ValueError(f"Scenario {scenario} not found for capacity {capacity}")
    return HYPERPARAMETERS[capacity][scenario]
