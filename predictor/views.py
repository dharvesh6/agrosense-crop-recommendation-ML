"""Django Web UI views for interactive crop prediction, insights, batch CSV, and history."""

from __future__ import annotations

import csv
import io
import json
import os

import pandas as pd
from django.contrib import messages
from django.core.paginator import Paginator
from django.http import HttpRequest, HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils.text import get_valid_filename
from django.views.decorators.http import require_POST

from predictor.constants import FEATURE_ORDER, FEATURE_SPEC_MAP, SAMPLE_PROFILES
from predictor.forms import BatchCSVUploadForm, CropPredictionForm
from predictor.models import BatchPredictionJob, PredictionRecord
from predictor.services.inference import (
    ModelArtifactNotFoundError,
    get_metrics,
    get_model_status,
    predict_batch,
    predict_single,
)
from predictor.services.records import (
    filter_prediction_history,
    log_batch_job,
    log_prediction,
    render_batch_results_csv,
    render_history_csv,
)


def _build_field_rows(form: CropPredictionForm) -> list[dict[str, object]]:
    """Pair each bound Django form field with its canonical FeatureSpec metadata."""
    return [
        {
            "field": form[name],
            "spec": FEATURE_SPEC_MAP[name],
        }
        for name in FEATURE_ORDER
    ]


def index(request: HttpRequest) -> HttpResponse:
    """Interactive soil & weather crop recommendation page."""
    form = CropPredictionForm(request.POST or None)
    prediction_result = None
    submitted_features = None
    artifact_error = None

    if request.method == "POST" and form.is_valid():
        submitted_features = form.to_feature_dict()
        try:
            prediction_result = predict_single(submitted_features, top_k=3)
            log_prediction(submitted_features, prediction_result, source=PredictionRecord.Source.UI)
        except ModelArtifactNotFoundError as exc:
            artifact_error = str(exc)

    context = {
        "active_nav": "predict",
        "form": form,
        "field_rows": _build_field_rows(form),
        "sample_profiles_json": json.dumps(SAMPLE_PROFILES),
        "sample_profiles": SAMPLE_PROFILES,
        "prediction": prediction_result,
        "submitted_features": submitted_features,
        "artifact_error": artifact_error,
        "model_status": get_model_status(),
        "recent_records": PredictionRecord.objects.all()[:5],
    }
    return render(request, "predictor/index.html", context)


def dashboard(request: HttpRequest) -> HttpResponse:
    """Model benchmark, feature importance, and dataset audit insights page."""
    metrics = get_metrics()
    model_status = get_model_status()

    context = {
        "active_nav": "dashboard",
        "metrics": metrics,
        "metrics_json": json.dumps(metrics) if metrics else "null",
        "model_status": model_status,
        "total_predictions": PredictionRecord.objects.count(),
        "total_batch_jobs": BatchPredictionJob.objects.count(),
    }
    return render(request, "predictor/dashboard.html", context)


def _read_uploaded_csv(raw_bytes: bytes) -> pd.DataFrame:
    """Decode uploaded CSV bytes across common encodings and delimiters."""
    last_decode_error: UnicodeDecodeError | None = None
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw_bytes.decode(encoding)
        except UnicodeDecodeError as exc:
            last_decode_error = exc
            continue

        try:
            df = pd.read_csv(io.StringIO(text))
            if len(df.columns) == 1:
                df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
            return df
        except pd.errors.EmptyDataError as exc:
            raise ValueError("Uploaded CSV file is empty.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"Malformed CSV formatting: {exc}") from exc

    raise ValueError(
        "Unable to decode CSV text encoding. Please save as UTF-8."
    ) from last_decode_error


def batch_predict_view(request: HttpRequest) -> HttpResponse:
    """Upload a soil CSV file, run batch inference, and preview/download results."""
    form = BatchCSVUploadForm(request.POST or None, request.FILES or None)
    batch_result = None
    error_message = None

    if request.method == "POST":
        request.session.pop("last_batch_csv", None)
        request.session.pop("last_batch_filename", None)

    if request.method == "POST" and form.is_valid():
        uploaded = form.cleaned_data["csv_file"]
        try:
            df = _read_uploaded_csv(uploaded.read())
            if len(df) == 0:
                raise ValueError("Uploaded CSV contains no data rows.")
            if len(df) > BatchCSVUploadForm.MAX_ROWS:
                raise ValueError(
                    f"CSV has {len(df)} rows; maximum allowed per upload is "
                    f"{BatchCSVUploadForm.MAX_ROWS}."
                )

            batch_result = predict_batch(df)
            log_batch_job(uploaded.name, batch_result)
            safe_name = get_valid_filename(os.path.basename(uploaded.name)) or "results.csv"
            request.session["last_batch_csv"] = render_batch_results_csv(batch_result)
            request.session["last_batch_filename"] = f"predicted_{safe_name}"
        except ModelArtifactNotFoundError as exc:
            error_message = str(exc)
        except Exception as exc:
            error_message = f"Unable to process CSV: {exc}"

    context = {
        "active_nav": "batch",
        "form": form,
        "batch_result": batch_result,
        "error_message": error_message,
        "recent_jobs": BatchPredictionJob.objects.all()[:5],
        "has_download": bool(request.session.get("last_batch_csv")),
    }
    return render(request, "predictor/batch.html", context)


def download_batch_results(request: HttpRequest) -> HttpResponse:
    """Download the most recent batch prediction CSV output stored in session."""
    csv_payload = request.session.get("last_batch_csv")
    if not csv_payload:
        messages.warning(request, "Run a batch prediction first before downloading results.")
        return redirect("predictor:batch")

    raw_name = request.session.get("last_batch_filename", "crop_predictions.csv")
    filename = get_valid_filename(os.path.basename(raw_name)) or "crop_predictions.csv"
    response = HttpResponse(csv_payload, content_type="text/csv; charset=utf-8")
    response["Content-Disposition"] = f'attachment; filename="{filename}"'
    return response


def download_batch_sample(request: HttpRequest) -> HttpResponse:
    """Download a valid sample CSV template (including a missing-value example)."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(FEATURE_ORDER)
    for idx, profile in enumerate(SAMPLE_PROFILES):
        values = profile["values"]
        row = [
            "" if idx == 0 and col == "N" else values[col]
            for col in FEATURE_ORDER
        ]
        writer.writerow(row)

    response = HttpResponse(output.getvalue(), content_type="text/csv; charset=utf-8")
    response["Content-Disposition"] = 'attachment; filename="sample_soil_plots.csv"'
    return response


def history_view(request: HttpRequest) -> HttpResponse:
    """Browse, filter, export, or delete persisted crop prediction history."""
    crop_filter = request.GET.get("crop", "").strip()
    source_filter = request.GET.get("source", "").strip()
    queryset = filter_prediction_history(crop=crop_filter, source=source_filter)

    if request.GET.get("export") == "csv":
        response = HttpResponse(
            render_history_csv(queryset),
            content_type="text/csv; charset=utf-8",
        )
        response["Content-Disposition"] = 'attachment; filename="prediction_history.csv"'
        return response

    paginator = Paginator(queryset, 15)
    page_obj = paginator.get_page(request.GET.get("page"))
    distinct_crops = (
        PredictionRecord.objects.order_by("predicted_crop")
        .values_list("predicted_crop", flat=True)
        .distinct()
    )

    context = {
        "active_nav": "history",
        "page_obj": page_obj,
        "crop_filter": crop_filter,
        "source_filter": source_filter,
        "distinct_crops": distinct_crops,
        "source_choices": PredictionRecord.Source.choices,
        "total_count": queryset.count(),
    }
    return render(request, "predictor/history.html", context)


@require_POST
def delete_prediction_record(request: HttpRequest, record_id: int) -> HttpResponse:
    """Delete a single prediction audit record."""
    record = get_object_or_404(PredictionRecord, pk=record_id)
    record.delete()
    messages.success(request, "Prediction record deleted.")
    return redirect("predictor:history")
