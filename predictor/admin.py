"""Django admin registrations for prediction audit logs."""

from django.contrib import admin

from .models import BatchPredictionJob, PredictionRecord


@admin.register(PredictionRecord)
class PredictionRecordAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "predicted_crop",
        "confidence",
        "model_name",
        "source",
        "nitrogen",
        "phosphorus",
        "potassium",
        "ph",
        "created_at",
    )
    list_filter = ("predicted_crop", "source", "model_name")
    search_fields = ("predicted_crop",)
    readonly_fields = ("created_at",)


@admin.register(BatchPredictionJob)
class BatchPredictionJobAdmin(admin.ModelAdmin):
    list_display = ("id", "filename", "total_rows", "succeeded_rows", "failed_rows", "created_at")
    readonly_fields = ("created_at",)
