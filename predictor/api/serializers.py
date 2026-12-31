"""DRF serializers for single/batch crop prediction, metrics, and history endpoints."""

from __future__ import annotations

import math

from rest_framework import serializers

from predictor.constants import FEATURE_SPEC_MAP
from predictor.models import PredictionRecord


def _validate_finite(value: float) -> None:
    """Reject NaN and Infinity floats in API payloads."""
    if not math.isfinite(value):
        raise serializers.ValidationError("Value must be a finite number.")


def _feature_field(name: str) -> serializers.FloatField:
    spec = FEATURE_SPEC_MAP[name]
    return serializers.FloatField(
        min_value=spec.min_val,
        max_value=spec.max_val,
        validators=[_validate_finite],
        help_text=f"{spec.label} in {spec.unit} ({spec.min_val} to {spec.max_val})",
    )


class CropInputSerializer(serializers.Serializer):
    """Input schema matching canonical soil and climate parameters."""

    N = _feature_field("N")
    P = _feature_field("P")
    K = _feature_field("K")
    temperature = _feature_field("temperature")
    humidity = _feature_field("humidity")
    ph = _feature_field("ph")
    rainfall = _feature_field("rainfall")


class BatchPredictRequestSerializer(serializers.Serializer):
    """Request payload for batch JSON predictions."""

    samples = CropInputSerializer(many=True, allow_empty=False, max_length=500)


class TopPredictionSerializer(serializers.Serializer):
    crop = serializers.CharField()
    display_name = serializers.CharField()
    category = serializers.CharField()
    probability = serializers.FloatField()


class FeatureAnalysisItemSerializer(serializers.Serializer):
    feature = serializers.CharField()
    label = serializers.CharField()
    unit = serializers.CharField()
    submitted = serializers.FloatField()
    ideal_min = serializers.FloatField()
    ideal_median = serializers.FloatField()
    ideal_max = serializers.FloatField()
    observed_min = serializers.FloatField()
    observed_max = serializers.FloatField()
    status = serializers.CharField()
    note = serializers.CharField()


class PredictionResponseSerializer(serializers.Serializer):
    record_id = serializers.IntegerField()
    predicted_crop = serializers.CharField()
    display_name = serializers.CharField()
    category = serializers.CharField()
    confidence = serializers.FloatField()
    model_name = serializers.CharField()
    top_predictions = TopPredictionSerializer(many=True)
    feature_analysis = FeatureAnalysisItemSerializer(many=True)


class PredictionRecordSerializer(serializers.ModelSerializer):
    """Serializer for persisted prediction audit log rows."""

    class Meta:
        model = PredictionRecord
        fields = [
            "id",
            "nitrogen",
            "phosphorus",
            "potassium",
            "temperature",
            "humidity",
            "ph",
            "rainfall",
            "predicted_crop",
            "confidence",
            "top_predictions",
            "model_name",
            "source",
            "created_at",
        ]
