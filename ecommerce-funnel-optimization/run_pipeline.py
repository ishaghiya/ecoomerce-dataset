"""
run_pipeline.py  —  Full end-to-end pipeline runner.
Executes all 10 phases in sequence with timing and error handling.
"""

import sys
import time
import importlib.util
import os

PHASES = [
    ('Phase 1  — Data Audit',             'src/01_data_audit.py',         'run_audit'),
    ('Phase 2  — Preprocessing',           'src/02_preprocessing.py',      'run_preprocessing'),
    ('Phase 3  — Funnel Construction',     'src/03_funnel_dataset.py',     'run_funnel_creation'),
    ('Phase 4  — Feature Engineering',    'src/04_feature_engineering.py','run_feature_engineering'),
    ('Phase 5  — Model Prep',             'src/05_model_prep.py',         'prepare_data'),
    ('Phase 6  — Baseline Modeling',      'src/06_baseline_model.py',     'train_baselines'),
    ('Phase 7  — Advanced Modeling',      'src/07_advanced_models.py',    'train_advanced_models'),
    ('Phase 8  — Evaluation',             'src/08_model_evaluation.py',   'evaluate_models'),
    ('Phase 9  — Explainability',         'src/09_explainability.py',     'run_explainability'),
    ('Phase 10 — Advanced Extensions',    'src/10_advanced_extensions.py','build_product_layer'),
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, 'src')

# Add src/ to Python path so modules can resolve `from utils import ...`
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


def load_module(path: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, os.path.join(BASE_DIR, path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def run_pipeline():
    print("\n" + "="*60)
    print("  E-Commerce Funnel Optimization Pipeline")
    print("="*60 + "\n")

    pipeline_start = time.time()

    for label, script_path, func_name in PHASES:
        print(f"\n>>  {label}")
        print(f"    Script: {script_path}")
        t0 = time.time()
        try:
            module = load_module(script_path, func_name)
            runner = getattr(module, func_name)
            runner()
            elapsed = time.time() - t0
            print(f"    [OK] Done in {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - t0
            print(f"    [FAIL] FAILED after {elapsed:.1f}s: {e}")
            sys.exit(1)

    total = time.time() - pipeline_start
    print(f"\n{'='*60}")
    print(f"  Pipeline complete in {total:.1f}s")
    print(f"  Outputs saved to: outputs/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    run_pipeline()
