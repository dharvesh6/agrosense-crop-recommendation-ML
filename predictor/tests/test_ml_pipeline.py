"""Tests for the leakage-free ML pipeline and inference services."""

from __future__ import annotations

import pandas as pd
import pytest
from django.conf import settings

from predictor.ml.pipeline import (
    BUNDLE_FILENAME,
    METRICS_FILENAME,
    PROFILES_FILENAME,
    train_and_export,
)
from predictor.services.inference import (
    ModelArtifactNotFoundError,
    clear_artifact_cache,
    predict_batch,
    predict_single,
)
from predictor.services.records import render_batch_results_csv


def test_train_and_export_on_dirty_dataset(tmp_path):
    """Training pipeline audits missing cells, avoids leakage, and saves all artifacts."""
    clear_artifact_cache()
    metrics = train_and_export(
        dataset_path=settings.DEFAULT_DATASET_PATH,
        artifact_dir=tmp_path,
        cv_folds=5,
    )

    assert (tmp_path / BUNDLE_FILENAME).exists()
    assert (tmp_path / METRICS_FILENAME).exists()
    assert (tmp_path / PROFILES_FILENAME).exists()

    audit = metrics["dataset_audit"]
    assert audit["total_rows"] == 2200
    assert audit["num_classes"] == 22
    assert audit["total_missing_values"] > 0
    assert metrics["selected_metrics"]["test_accuracy"] >= 95.0
    assert len(metrics["model_comparison"]) == 4


def test_predict_single_and_batch_imputation(tmp_path):
    """Inference returns Top-3 predictions and handles missing/invalid batch cells cleanly."""
    clear_artifact_cache()
    train_and_export(
        dataset_path=settings.DEFAULT_DATASET_PATH,
        artifact_dir=tmp_path,
        cv_folds=3,
    )

    single = predict_single(
        {
            "N": 90.0,
            "P": 42.0,
            "K": 43.0,
            "temperature": 20.88,
            "humidity": 82.0,
            "ph": 6.50,
            "rainfall": 202.94,
        },
        top_k=3,
        artifact_dir=tmp_path,
    )
    assert single["predicted_crop"] == "rice"
    assert len(single["top_predictions"]) == 3
    assert single["confidence"] > 50.0
    assert len(single["feature_analysis"]) == 7

    batch_df = pd.DataFrame(
        [
            {
                "N": None,
                "P": 46.0,
                "K": 42.0,
                "temperature": 23.98,
                "humidity": 81.45,
                "ph": 7.50,
                "rainfall": 250.08,
            },
            {
                "N": 40.0,
                "P": 72.0,
                "K": 77.0,
                "temperature": 17.02,
                "humidity": 16.99,
                "ph": 25.0,  # Out-of-range soil pH (>14)
                "rainfall": 88.55,
            },
        ]
    )
    batch_out = predict_batch(batch_df, artifact_dir=tmp_path)
    assert batch_out["total_rows"] == 2
    assert batch_out["succeeded_rows"] == 1
    assert batch_out["failed_rows"] == 1
    assert batch_out["results"][0]["status"] == "ok"
    assert batch_out["results"][0]["predicted_crop"] == "rice"
    assert batch_out["results"][1]["status"] == "error"

    alias_df = pd.DataFrame(
        [
            {
                " nitrogen ": 90.0,
                "p": 42.0,
                "potassium": 43.0,
                "temp": 20.88,
                "Humidity": 82.0,
                "Soil pH": 6.50,
                "rain": 202.94,
            }
        ]
    )
    alias_out = predict_batch(alias_df, artifact_dir=tmp_path)
    assert alias_out["succeeded_rows"] == 1
    assert alias_out["results"][0]["predicted_crop"] == "rice"

    bad_df = pd.DataFrame([{"foo": 1, "bar": 2}])
    with pytest.raises(ValueError, match="Found columns: foo, bar"):
        predict_batch(bad_df, artifact_dir=tmp_path)

    custom_idx_df = pd.DataFrame(
        [
            {
                "N": 90.0,
                "P": 42.0,
                "K": 43.0,
                "temperature": -2.5,
                "humidity": 82.0,
                "ph": 6.50,
                "rainfall": 202.94,
            },
            {
                "N": "=CMD()",
                "P": 42.0,
                "K": 43.0,
                "temperature": 20.0,
                "humidity": 82.0,
                "ph": 6.50,
                "rainfall": 202.94,
            },
        ],
        index=["plot-a", "plot-b"],
    )
    custom_out = predict_batch(custom_idx_df, artifact_dir=tmp_path)
    assert custom_out["results"][0]["row_number"] == 1
    assert custom_out["results"][1]["row_number"] == 2
    assert custom_out["results"][1]["status"] == "error"

    exported_csv = render_batch_results_csv(custom_out)
    assert ",-2.5," in exported_csv
    assert ",'=CMD()," in exported_csv

    wide_df = pd.DataFrame([{f"c{i}": i for i in range(15)}])
    with pytest.raises(ValueError, match=r"\(\+3 more\)"):
        predict_batch(wide_df, artifact_dir=tmp_path)


def test_missing_artifacts_raise_clear_error(tmp_path):
    """Predicting against an empty artifact directory raises ModelArtifactNotFoundError."""
    clear_artifact_cache()
    with pytest.raises(ModelArtifactNotFoundError):
        predict_single(
            {
                "N": 90.0,
                "P": 42.0,
                "K": 43.0,
                "temperature": 21.0,
                "humidity": 82.0,
                "ph": 6.5,
                "rainfall": 200.0,
            },
            artifact_dir=tmp_path,
        )
