"""Воспроизводимый выбор ансамбля по ROC-AUC только на train."""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from grader_contracts.ensembles import EnsembleInput, EnsembleResult


def candidate_models(random_seed=42):
    """Небольшая заранее заданная сетка; одинаковые folds для всех моделей."""
    models = {
        "Random Forest (leaf=1)": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=1, random_state=random_seed, n_jobs=1),
        "Random Forest (leaf=4)": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=4, random_state=random_seed, n_jobs=1),
        "Extra Trees (leaf=2)": ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=2, random_state=random_seed, n_jobs=1),
        "Gradient Boosting (depth=1)": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=1, random_state=random_seed),
        "Gradient Boosting (depth=2)": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=2,
            min_samples_leaf=10, random_state=random_seed),
    }
    for name, model in models.items():
        # Числовые признаки озраст, аполняем пропуски медианой текстовые признаки Заполняем пропуски и преобразуем текст в числа
        preprocessing = ColumnTransformer([
            ("numeric", SimpleImputer(strategy="median"),
             make_column_selector(dtype_include=np.number)),
            ("categorical", Pipeline([
                # most_frequent — заполнение пропусков наиболее часто встречающимся значением в столбце.
                ("impute", SimpleImputer(strategy="most_frequent")),
                # Преобразуем категории в числовые столбцы.
                ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), make_column_selector(dtype_exclude=np.number)),
        ])
        yield name, Pipeline([("prepare", preprocessing), ("model", model)])


def as_frame(features):
    import pandas as pd
    return features if isinstance(features, pd.DataFrame) else pd.DataFrame(features)


def select_model(features, target, random_seed=42):
    """Возвращает необученный победивший pipeline и train-CV результаты."""
    features = as_frame(features)
    # Настраиваем разделение обучающих данных для кросс-валидации.
    folds = StratifiedKFold(
        n_splits=5,              # Разделяем выборку на 5 частей.
        shuffle=True,            # Перемешиваем данные перед разделением.
        random_state=random_seed # Фиксируем случайность для воспроизводимости.
    )
    rows = []
    # -np.inf — отрицательная бесконечность
    best_score, best_name, best_model = -np.inf, None, None
    for name, model in candidate_models(random_seed):
        # Запускаем кросс-валидацию для текущей модели.
        # Модель обучается 5 раз на разных частях выборки.
        # На каждом этапе рассчитываются метрики на валидационных данных.
        scores = cross_validate(
            model,           # Текущая модель с предобработкой.
            features,        # Обучающие признаки.
            target,          # Правильные ответы.
            cv=folds,        # Правила разделения выборки.
            n_jobs=1,        # Последовательное выполнение.
            scoring=["roc_auc", "accuracy", "precision", "recall", "f1"]
        )
        row = {"model_name": name}
        for metric in ("roc_auc", "accuracy", "precision", "recall", "f1"):
            row[metric] = float(np.mean(scores["test_" + metric]))
            # Standard Deviation (стандартное отклонение)
            row[metric + "_std"] = float(np.std(scores["test_" + metric]))
        rows.append(row)
        if row["roc_auc"] > best_score:
            best_score, best_name, best_model = row["roc_auc"], name, model
    return best_name, best_model, rows


def evaluate_model(name, model, features, target):
    # Получаем вероятности принадлежности к классу 1.
    probabilities = model.predict_proba(as_frame(features))[:, list(model.classes_).index(1)]
    predictions = (probabilities >= 0.5).astype(int)
     # Формируем и возвращаем итоговый результат эксперимента.
    return EnsembleResult(
        model_name=name,             # Название модели.
        probabilities=probabilities, # Вероятности класса 1.
        predictions=predictions,     # Предсказанные классы 0 или 1.

        # Оцениваем способность модели различать классы.
        roc_auc=float(roc_auc_score(target, probabilities)),

        # Доля правильных предсказаний.
        accuracy=float(accuracy_score(target, predictions)),

        # Доля правильных среди предсказанных единиц.
        precision=float(precision_score(target, predictions, zero_division=0)),

        # Доля найденных единиц среди всех реальных единиц.
        recall=float(recall_score(target, predictions, zero_division=0)),

        # Баланс между Precision и Recall.
        f1=float(f1_score(target, predictions, zero_division=0)),
    )


def run_ensemble_experiment(data: EnsembleInput) -> EnsembleResult:
    """Выбор по train-CV, fit на полном train, единственная оценка на test.

    Требуется бинарная цель 0/1 и минимум пять примеров каждого класса в train.
    test_target используется исключительно для расчёта итоговых метрик.
    """
    features = as_frame(data.train_features)
    name, model, _ = select_model(features, data.train_target, data.random_seed)
    model.fit(features, data.train_target)
    return evaluate_model(name, model, data.test_features, data.test_target)
