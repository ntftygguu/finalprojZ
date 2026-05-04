from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset_clean"
RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_PATH = PROJECT_ROOT / "cancer_model.keras"

CLASS_NAMES = ["normal", "cancer"]

CONFIG = {
    "dataset_dir": str(DATASET_DIR),
    "results_dir": str(RESULTS_DIR),
    "model_path": str(MODEL_PATH),
    "img_size": 224,
    "batch_size": 16,
    "seed": 42,
    "epochs": 30,
    "fine_tune_epochs": 10,
    "monitor_metric": "val_auc",
    "learning_rate": 1e-4,
    "fine_tune_lr": 1e-5,
    "weight_decay": 1e-4,
    "fine_tune_weight_decay": 1e-5,
    "min_learning_rate": 1e-7,
    "dropout_rate": 0.4,
    "dense_units_1": 256,
    "dense_units_2": 128,
    "l2_reg": 1e-4,
    "focal_gamma": 2.0,
    "patience": 8,
    "shuffle_buffer": 1000,
    "fine_tune_layers": 20,
    "decision_threshold": 0.3,
    "augmentation": {
        "flip": "horizontal",
        "rotation": 0.1,
        "zoom": 0.1,
        "contrast": 0.1,
        "brightness": 0.1,
        "noise_std": 0.01,
    },
}
