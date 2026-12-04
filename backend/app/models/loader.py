import sys
import os

# Add parent directory to path (go up 3 levels: loader.py -> models -> app -> backend -> root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from predict import load_model, load_scalers

_models_cache = {}
_scalers_cache = {}

def get_model(capacity: str, scenario: str = "default"):
    """Get cached model or load if not cached."""
    cache_key = f"{capacity}_{scenario}"
    if cache_key not in _models_cache:
        from core.config.config import configs
        
        if scenario == "default":
            cfg = configs["models_config"][capacity]
            model_path = cfg['model_path']
            metrics_dir = cfg['metrics_dir']
        else:
            # Scenario model paths
            model_path = f"results/prabayar_{capacity}/{scenario}/models/model_{capacity}_{scenario}.json"
            metrics_dir = f"results/prabayar_{capacity}/{scenario}/metrics"
        
        _models_cache[cache_key] = load_model(model_path, capacity)
        _scalers_cache[cache_key] = load_scalers(metrics_dir)

    return _models_cache[cache_key], _scalers_cache[cache_key]

def preload_all_models():
    """Preload all models (3 capacities x default + 4 scenarios)."""
    for capacity in ["900", "1300", "2200"]:
        get_model(capacity, "default")
        for scenario in ["S1_watt_all", "S2_watt_fs", "S3_ordinal_all", "S4_ordinal_fs"]:
            try:
                get_model(capacity, scenario)
            except Exception as e:
                print(f"Warning: Could not load {capacity}/{scenario}: {e}")
    return _models_cache, _scalers_cache
