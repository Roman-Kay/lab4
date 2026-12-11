"""Запуск исследования: python run_experiments.py."""
import json
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

from ensemble_models import as_frame, evaluate_model, select_model


def main():
    root = Path(__file__).resolve().parent
    frame = pd.read_csv(root / "german.csv", sep=";")
    features, target = frame.drop(columns="Creditability"), frame["Creditability"]
    train_x, test_x, train_y, test_y = train_test_split(
        features, target, test_size=0.25, stratify=target, random_state=42)
    name, model, experiments = select_model(train_x, train_y, 42)
    model.fit(as_frame(train_x), train_y)
    result = asdict(evaluate_model(name, model, test_x, test_y))
    result.pop("probabilities")
    result.pop("predictions")
    payload = {
        "seed": 42, "test_size": 0.25, "cv_folds": 5,
        "selection_criterion": "maximum mean train-CV ROC-AUC",
        "rows": len(frame), "features": len(features.columns),
        "missing_values": int(features.isna().sum().sum()),
        "train_class_counts": {str(k): int(v) for k, v in train_y.value_counts().items()},
        "test_class_counts": {str(k): int(v) for k, v in test_y.value_counts().items()},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        "experiments_train_cv": experiments, "selected_test_result": result,
    }
    (root / "experiment_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
