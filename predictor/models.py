"""Database models for storing crop prediction audit logs and batch jobs."""

from __future__ import annotations

from django.db import models


class PredictionRecord(models.Model):
    """Persisted single prediction with soil/climate input snapshot."""

    class Source(models.TextChoices):
        UI = "ui", "Web UI"
        API = "api", "REST API"

    nitrogen = models.FloatField(help_text="Nitrogen content (mg/kg)")
    phosphorus = models.FloatField(help_text="Phosphorus content (mg/kg)")
    potassium = models.FloatField(help_text="Potassium content (mg/kg)")
    temperature = models.FloatField(help_text="Ambient temperature (°C)")
    humidity = models.FloatField(help_text="Relative humidity (%)")
    ph = models.FloatField(help_text="Soil pH (0-14)")
    rainfall = models.FloatField(help_text="Seasonal rainfall (mm)")

    predicted_crop = models.CharField(max_length=64, db_index=True)
    confidence = models.FloatField(help_text="Top prediction probability percentage")
    top_predictions = models.JSONField(default=list)
    model_name = models.CharField(max_length=64)
    source = models.CharField(
        max_length=16,
        choices=Source.choices,
        default=Source.UI,
        db_index=True,
    )
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.predicted_crop} ({self.confidence:.1f}%) via {self.source}"


class BatchPredictionJob(models.Model):
    """Audit record for a CSV batch prediction upload."""

    filename = models.CharField(max_length=255)
    total_rows = models.PositiveIntegerField()
    succeeded_rows = models.PositiveIntegerField()
    failed_rows = models.PositiveIntegerField(default=0)
    summary_counts = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.filename} ({self.succeeded_rows}/{self.total_rows} rows)"
