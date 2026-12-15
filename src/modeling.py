"""Model training, evaluation, and artifact persistence for Adult Census Income."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import (
    MODEL_CATEGORICAL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    POSITIVE_LABEL,
    TARGET_COLUMN,
    load_raw_data,
    prepare_features_df,
)

MODEL_BUNDLE_PATH = Path(__file__).resolve().parent.parent / "models" / "trained_bundle.joblib"
FEATURE_COLUMNS = MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Create a ColumnTransformer for numeric scaling and categorical one-hot encoding."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, MODEL_NUMERIC_FEATURES),
            ("cat", categorical_pipeline, MODEL_CATEGORICAL_FEATURES),
        ]
    )


def get_candidate_models(use_balanced_weights: bool = False) -> dict[str, Any]:
    """Return candidate scikit-learn classifiers configured for tabular census data."""
    weight_mode = "balanced" if use_balanced_weights else None
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight=weight_mode,
            random_state=42,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10,
            min_samples_leaf=15,
            class_weight=weight_mode,
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=5,
            class_weight=weight_mode,
            n_jobs=-1,
            random_state=42,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=31,
            class_weight=weight_mode,
            random_state=42,
        ),
    }


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 200) -> tuple[list[float], list[float]]:
    """Reduce curve arrays to a compact list of points for fast chart rendering."""
    if len(x) <= max_points:
        return [float(v) for v in x], [float(v) for v in y]
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [float(v) for v in x[idx]], [float(v) for v in y[idx]]


def evaluate_pipeline(
    name: str,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    train_seconds: float,
) -> dict[str, Any]:
    """Compute metrics, curves, confusion matrix, and permutation importances."""
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    precision_arr, recall_arr, _ = precision_recall_curve(y_test, y_proba)
    fpr_ds, tpr_ds = _downsample_curve(fpr, tpr)
    rec_ds, prec_ds = _downsample_curve(recall_arr[::-1], precision_arr[::-1])

    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        target_names=["<=50K", ">50K"],
        output_dict=True,
        zero_division=0,
    )

    sample_n = min(1500, len(X_test))
    perm = permutation_importance(
        pipeline,
        X_test.iloc[:sample_n],
        y_test[:sample_n],
        n_repeats=3,
        scoring="roc_auc",
        random_state=42,
        n_jobs=1,
    )
    importance_df = (
        pd.DataFrame(
            {
                "Fitur": FEATURE_COLUMNS,
                "Importance": perm.importances_mean,
                "Std": perm.importances_std,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "model_name": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "pr_auc": float(average_precision_score(y_test, y_proba)),
        "train_seconds": float(train_seconds),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "roc_curve": {"fpr": fpr_ds, "tpr": tpr_ds},
        "pr_curve": {"recall": rec_ds, "precision": prec_ds},
        "feature_importance": importance_df,
    }


def train_and_evaluate_all(
    raw_df: pd.DataFrame | None = None,
    test_size: float = 0.2,
    missing_strategy: str = "most_frequent",
    use_balanced_weights: bool = False,
) -> dict[str, Any]:
    """Run preprocessing, train all candidate models, and return a complete artifact bundle."""
    if raw_df is None:
        raw_df = load_raw_data()

    cleaned_df = prepare_features_df(raw_df, missing_strategy=missing_strategy, drop_duplicates=True)
    X = cleaned_df[FEATURE_COLUMNS].copy()
    y = (cleaned_df[TARGET_COLUMN] == POSITIVE_LABEL).astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=42,
    )

    models = get_candidate_models(use_balanced_weights=use_balanced_weights)
    pipelines: dict[str, Pipeline] = {}
    evaluations: dict[str, dict[str, Any]] = {}
    leaderboard_rows: list[dict[str, Any]] = []

    for name, estimator in models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        metrics = evaluate_pipeline(name, pipe, X_test, y_test, elapsed)
        pipelines[name] = pipe
        evaluations[name] = metrics
        leaderboard_rows.append(
            {
                "Model": name,
                "Accuracy": metrics["accuracy"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1-Score": metrics["f1_score"],
                "ROC-AUC": metrics["roc_auc"],
                "PR-AUC": metrics["pr_auc"],
                "Train Time (s)": metrics["train_seconds"],
            }
        )

    leaderboard_df = (
        pd.DataFrame(leaderboard_rows)
        .sort_values(by=["ROC-AUC", "F1-Score"], ascending=False)
        .reset_index(drop=True)
    )
    best_model_name = str(leaderboard_df.loc[0, "Model"])

    transformed_sample = pipelines[best_model_name].named_steps["preprocessor"].transform(X_train.iloc[:5])
    feature_names_out = pipelines[best_model_name].named_steps["preprocessor"].get_feature_names_out().tolist()

    category_options = {
        col: sorted(cleaned_df[col].dropna().astype(str).unique().tolist())
        for col in MODEL_CATEGORICAL_FEATURES
    }

    positive_means = cleaned_df.loc[cleaned_df[TARGET_COLUMN] == POSITIVE_LABEL, MODEL_NUMERIC_FEATURES].mean().to_dict()
    negative_means = cleaned_df.loc[cleaned_df[TARGET_COLUMN] != POSITIVE_LABEL, MODEL_NUMERIC_FEATURES].mean().to_dict()

    return {
        "sklearn_version": sklearn.__version__,
        "config": {
            "test_size": test_size,
            "missing_strategy": missing_strategy,
            "use_balanced_weights": use_balanced_weights,
        },
        "split_info": {
            "total_cleaned_rows": int(len(cleaned_df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_positive_rate": float(y_train.mean()),
            "test_positive_rate": float(y_test.mean()),
            "encoded_feature_count": int(transformed_sample.shape[1]),
            "encoded_feature_names_sample": feature_names_out[:20],
        },
        "leaderboard": leaderboard_df,
        "best_model_name": best_model_name,
        "pipelines": pipelines,
        "evaluations": evaluations,
        "category_options": category_options,
        "profile_benchmarks": {
            "positive_means": {k: float(v) for k, v in positive_means.items()},
            "negative_means": {k: float(v) for k, v in negative_means.items()},
        },
    }


def save_bundle(bundle: dict[str, Any], path: Path = MODEL_BUNDLE_PATH) -> Path:
    """Persist trained pipelines and evaluation metadata to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return path


def load_or_train_bundle(path: Path = MODEL_BUNDLE_PATH) -> tuple[dict[str, Any], str]:
    """Load pre-trained bundle if sklearn version matches; otherwise retrain safely."""
    if path.exists():
        try:
            bundle = joblib.load(path)
            if bundle.get("sklearn_version") == sklearn.__version__:
                return bundle, "pretrained"
        except Exception:
            pass

    bundle = train_and_evaluate_all()
    return bundle, "retrained"
