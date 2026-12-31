"""Database persistence and CSV export helpers for prediction records."""

from __future__ import annotations

import csv
import io
from typing import Any

from django.db.models import QuerySet

from predictor.constants import FEATURE_ORDER
from predictor.models import BatchPredictionJob, PredictionRecord


def log_prediction(
    features: dict[str, float],
    prediction_result: dict[str, Any],
    source: str = PredictionRecord.Source.UI,
) -> PredictionRecord:
    """Persist a single crop prediction and its input features to the database."""
    return PredictionRecord.objects.create(
        nitrogen=features["N"],
        phosphorus=features["P"],
        potassium=features["K"],
        temperature=features["temperature"],
        humidity=features["humidity"],
        ph=features["ph"],
        rainfall=features["rainfall"],
        predicted_crop=prediction_result["predicted_crop"],
        confidence=prediction_result["confidence"],
        top_predictions=prediction_result["top_predictions"],
        model_name=prediction_result["model_name"],
        source=source,
    )


def log_batch_job(filename: str, batch_result: dict[str, Any]) -> BatchPredictionJob:
    """Persist summary audit metadata for a completed batch prediction job."""
    return BatchPredictionJob.objects.create(
        filename=filename,
        total_rows=batch_result["total_rows"],
        succeeded_rows=batch_result["succeeded_rows"],
        failed_rows=batch_result["failed_rows"],
        summary_counts=batch_result["summary_counts"],
    )


def filter_prediction_history(
    crop: str = "",
    source: str = "",
) -> QuerySet[PredictionRecord]:
    """Return filtered PredictionRecord queryset ordered newest-first."""
    qs = PredictionRecord.objects.all()
    if crop:
        qs = qs.filter(predicted_crop__iexact=crop.strip())
    if source:
        qs = qs.filter(source=source.strip())
    return qs


def _safe_csv_cell(value: object) -> object:
    """Neutralize spreadsheet formula-injection prefixes on non-numeric strings."""
    if not isinstance(value, str):
        return value
    stripped = value.lstrip()
    if not stripped:
        return value
    try:
        float(stripped)
        return value
    except ValueError:
        if stripped[0] in {"=", "+", "-", "@", "\t", "\r"}:
            return f"'{value}"
        return value


def render_batch_results_csv(batch_result: dict[str, Any]) -> str:
    """Serialize batch prediction results into a downloadable CSV string."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "row_number",
            *FEATURE_ORDER,
            "status",
            "predicted_crop",
            "confidence_pct",
            "error",
        ]
    )
    for row in batch_result["results"]:
        inputs = row["inputs"]
        writer.writerow(
            [
                row["row_number"],
                *(_safe_csv_cell(inputs.get(col, "")) for col in FEATURE_ORDER),
                row["status"],
                _safe_csv_cell(row["predicted_crop"] or ""),
                row["confidence"] if row["confidence"] is not None else "",
                _safe_csv_cell(row["error"] or ""),
            ]
        )
    return output.getvalue()


def render_history_csv(records: QuerySet[PredictionRecord]) -> str:
    """Serialize PredictionRecord queryset into a downloadable CSV string."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "id",
            "created_at",
            "source",
            "model_name",
            *FEATURE_ORDER,
            "predicted_crop",
            "confidence_pct",
        ]
    )
    for rec in records:
        writer.writerow(
            [
                rec.id,
                rec.created_at.isoformat(),
                rec.source,
                _safe_csv_cell(rec.model_name),
                rec.nitrogen,
                rec.phosphorus,
                rec.potassium,
                rec.temperature,
                rec.humidity,
                rec.ph,
                rec.rainfall,
                _safe_csv_cell(rec.predicted_crop),
                rec.confidence,
            ]
        )
    return output.getvalue()
