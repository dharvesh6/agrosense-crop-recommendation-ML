"""Leakage-free ML training, cross-validation benchmarking, and artifact export."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from predictor.constants import FEATURE_ORDER

BUNDLE_FILENAME = "crop_model_bundle.joblib"
METRICS_FILENAME = "metrics.json"
PROFILES_FILENAME = "crop_profiles.json"


def load_and_audit_dataset(csv_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load CSV data, validate columns, normalize labels, and audit missing values."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    required_columns = set(FEATURE_ORDER) | {"label"}
    missing_cols = sorted(required_columns - set(df.columns))
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    for col in FEATURE_ORDER:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_counts = {col: int(df[col].isna().sum()) for col in FEATURE_ORDER}
    class_counts = {
        str(crop): int(count)
        for crop, count in df["label"].value_counts().sort_index().items()
    }

    audit = {
        "total_rows": int(len(df)),
        "num_features": len(FEATURE_ORDER),
        "num_classes": len(class_counts),
        "missing_values_by_feature": missing_counts,
        "total_missing_values": int(sum(missing_counts.values())),
        "class_distribution": class_counts,
    }
    return df, audit


def build_candidate_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    """Construct leakage-free candidate pipelines for model benchmarking."""
    return {
        "Random Forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("classifier", DecisionTreeClassifier(random_state=random_state)),
            ]
        ),
        "SVM (RBF)": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    CalibratedClassifierCV(
                        estimator=SVC(kernel="rbf", C=10.0, random_state=random_state),
                        cv=3,
                        ensemble=False,
                    ),
                ),
            ]
        ),
        "SVM (Linear)": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    CalibratedClassifierCV(
                        estimator=SVC(kernel="linear", random_state=random_state),
                        cv=3,
                        ensemble=False,
                    ),
                ),
            ]
        ),
    }


def _extract_feature_importances(
    pipeline: Pipeline,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
    random_state: int = 42,
) -> dict[str, float]:
    """Extract normalized feature importance percentages for the winning model."""
    classifier = pipeline.named_steps["classifier"]
    if hasattr(classifier, "feature_importances_"):
        raw_scores = np.asarray(classifier.feature_importances_, dtype=float)
    else:
        perm = permutation_importance(
            pipeline,
            x_test,
            y_test,
            n_repeats=5,
            random_state=random_state,
            n_jobs=-1,
        )
        raw_scores = np.maximum(perm.importances_mean, 0.0)

    total = float(raw_scores.sum()) or 1.0
    normalized = {
        feature: round(float(score / total * 100.0), 2)
        for feature, score in zip(FEATURE_ORDER, raw_scores, strict=True)
    }
    return dict(sorted(normalized.items(), key=lambda item: item[1], reverse=True))


def compute_crop_profiles(df: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    """Compute per-crop feature quantiles for agronomic explainability."""
    profiles: dict[str, dict[str, dict[str, float]]] = {}
    for crop, group in df.groupby("label"):
        crop_stats: dict[str, dict[str, float]] = {}
        for feature in FEATURE_ORDER:
            series = group[feature].dropna()
            if series.empty:
                continue
            crop_stats[feature] = {
                "min": round(float(series.min()), 2),
                "p25": round(float(series.quantile(0.25)), 2),
                "median": round(float(series.median()), 2),
                "mean": round(float(series.mean()), 2),
                "p75": round(float(series.quantile(0.75)), 2),
                "max": round(float(series.max()), 2),
            }
        profiles[str(crop)] = crop_stats
    return profiles


def train_and_export(
    dataset_path: Path,
    artifact_dir: Path,
    test_size: float = 0.2,
    random_state: int = 42,
    cv_folds: int = 5,
) -> dict[str, Any]:
    """Train candidate models, select the best pipeline, and save artifacts & metrics."""
    df, audit = load_and_audit_dataset(dataset_path)
    x = df[list(FEATURE_ORDER)]
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["label"])

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    candidates = build_candidate_pipelines(random_state=random_state)

    benchmark_results: list[dict[str, Any]] = []
    trained_pipelines: dict[str, Pipeline] = {}

    for model_name, pipeline in candidates.items():
        cv_scores = cross_val_score(pipeline, x_train, y_train, cv=cv, scoring="accuracy")
        pipeline.fit(x_train, y_train)
        y_pred = pipeline.predict(x_test)

        trained_pipelines[model_name] = pipeline
        benchmark_results.append(
            {
                "model_name": model_name,
                "cv_mean_accuracy": round(float(cv_scores.mean() * 100.0), 2),
                "cv_std_accuracy": round(float(cv_scores.std() * 100.0), 2),
                "test_accuracy": round(float(accuracy_score(y_test, y_pred) * 100.0), 2),
                "macro_precision": round(
                    float(precision_score(y_test, y_pred, average="macro", zero_division=0) * 100),
                    2,
                ),
                "macro_recall": round(
                    float(recall_score(y_test, y_pred, average="macro", zero_division=0) * 100),
                    2,
                ),
                "macro_f1": round(
                    float(f1_score(y_test, y_pred, average="macro", zero_division=0) * 100),
                    2,
                ),
            }
        )

    benchmark_results.sort(
        key=lambda row: (row["cv_mean_accuracy"], row["test_accuracy"]),
        reverse=True,
    )
    best_summary = benchmark_results[0]
    best_name = best_summary["model_name"]
    best_pipeline = trained_pipelines[best_name]

    y_best_pred = best_pipeline.predict(x_test)
    report_dict = classification_report(
        y_test,
        y_best_pred,
        target_names=[str(cls) for cls in label_encoder.classes_],
        output_dict=True,
        zero_division=0,
    )
    per_class_f1 = {
        crop: round(float(report_dict[crop]["f1-score"] * 100.0), 2)
        for crop in label_encoder.classes_
        if crop in report_dict
    }

    feature_importances = _extract_feature_importances(
        best_pipeline,
        x_test,
        y_test,
        random_state=random_state,
    )
    crop_profiles = compute_crop_profiles(df)

    trained_at = datetime.now(UTC).isoformat()
    artifact_dir.mkdir(parents=True, exist_ok=True)

    bundle = {
        "model_name": best_name,
        "pipeline": best_pipeline,
        "label_encoder": label_encoder,
        "feature_names": list(FEATURE_ORDER),
        "classes": [str(cls) for cls in label_encoder.classes_],
        "trained_at": trained_at,
        "dataset_rows": audit["total_rows"],
    }
    joblib.dump(bundle, artifact_dir / BUNDLE_FILENAME)

    metrics_payload: dict[str, Any] = {
        "trained_at": trained_at,
        "selected_model": best_name,
        "selected_metrics": best_summary,
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "cv_folds": cv_folds,
        "dataset_audit": audit,
        "model_comparison": benchmark_results,
        "feature_importances": feature_importances,
        "per_class_f1": per_class_f1,
    }

    (artifact_dir / METRICS_FILENAME).write_text(
        json.dumps(metrics_payload, indent=2),
        encoding="utf-8",
    )
    (artifact_dir / PROFILES_FILENAME).write_text(
        json.dumps(crop_profiles, indent=2),
        encoding="utf-8",
    )

    return metrics_payload
