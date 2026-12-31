"""API v1 URL routing."""

from django.urls import path

from .views import (
    BatchPredictAPIView,
    HealthCheckAPIView,
    ModelMetricsAPIView,
    PredictCropAPIView,
    PredictionHistoryListAPIView,
)

app_name = "predictor_api"

urlpatterns = [
    path("health/", HealthCheckAPIView.as_view(), name="health"),
    path("predict/", PredictCropAPIView.as_view(), name="predict"),
    path("predict/batch/", BatchPredictAPIView.as_view(), name="batch-predict"),
    path("metrics/", ModelMetricsAPIView.as_view(), name="metrics"),
    path("history/", PredictionHistoryListAPIView.as_view(), name="history"),
]
