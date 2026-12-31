"""REST API views for crop inference, batch scoring, model metrics, and history."""

from __future__ import annotations

import pandas as pd
from drf_spectacular.utils import extend_schema
from rest_framework import generics, status
from rest_framework.response import Response
from rest_framework.views import APIView

from predictor.models import PredictionRecord
from predictor.services.inference import (
    ModelArtifactNotFoundError,
    get_metrics,
    get_model_status,
    predict_batch,
    predict_single,
)
from predictor.services.records import filter_prediction_history, log_batch_job, log_prediction

from .serializers import (
    BatchPredictRequestSerializer,
    CropInputSerializer,
    PredictionRecordSerializer,
    PredictionResponseSerializer,
)


class HealthCheckAPIView(APIView):
    """Verify service health and ML model artifact readiness."""

    @extend_schema(summary="Health and model readiness check")
    def get(self, request):
        model_status = get_model_status()
        http_status = (
            status.HTTP_200_OK
            if model_status["model_loaded"]
            else status.HTTP_503_SERVICE_UNAVAILABLE
        )
        return Response(
            {
                "status": "ok" if model_status["model_loaded"] else "degraded",
                **model_status,
            },
            status=http_status,
        )


class PredictCropAPIView(APIView):
    """Predict the best crops for a single soil and climate reading."""

    @extend_schema(
        summary="Predict top-3 recommended crops",
        request=CropInputSerializer,
        responses={201: PredictionResponseSerializer},
    )
    def post(self, request):
        serializer = CropInputSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        features = dict(serializer.validated_data)

        try:
            result = predict_single(features, top_k=3)
        except ModelArtifactNotFoundError as exc:
            return Response(
                {"detail": str(exc)},
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )

        record = log_prediction(features, result, source=PredictionRecord.Source.API)
        return Response({"record_id": record.id, **result}, status=status.HTTP_201_CREATED)


class BatchPredictAPIView(APIView):
    """Run batch predictions for up to 500 JSON soil samples."""

    @extend_schema(
        summary="Batch crop prediction from JSON samples",
        request=BatchPredictRequestSerializer,
    )
    def post(self, request):
        serializer = BatchPredictRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        samples = [dict(item) for item in serializer.validated_data["samples"]]

        try:
            batch_result = predict_batch(pd.DataFrame(samples))
        except ModelArtifactNotFoundError as exc:
            return Response(
                {"detail": str(exc)},
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        log_batch_job("api_batch.json", batch_result)
        return Response(batch_result, status=status.HTTP_200_OK)


class ModelMetricsAPIView(APIView):
    """Return latest training benchmark metrics and dataset audit summary."""

    @extend_schema(summary="Retrieve model benchmark & dataset metrics")
    def get(self, request):
        metrics = get_metrics()
        if metrics is None:
            return Response(
                {"detail": "Metrics not generated yet. Run `python manage.py train_model`."},
                status=status.HTTP_404_NOT_FOUND,
            )
        return Response(metrics, status=status.HTTP_200_OK)


class PredictionHistoryListAPIView(generics.ListAPIView):
    """List persisted crop predictions, optionally filtered by crop or source."""

    serializer_class = PredictionRecordSerializer

    def get_queryset(self):
        crop = self.request.query_params.get("crop", "")
        source = self.request.query_params.get("source", "")
        return filter_prediction_history(crop=crop, source=source)
