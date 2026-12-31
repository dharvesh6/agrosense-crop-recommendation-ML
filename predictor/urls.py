"""URL routing for the predictor Web UI."""

from django.urls import path

from . import views

app_name = "predictor"

urlpatterns = [
    path("", views.index, name="index"),
    path("dashboard/", views.dashboard, name="dashboard"),
    path("batch/", views.batch_predict_view, name="batch"),
    path("batch/sample/", views.download_batch_sample, name="batch-sample"),
    path("batch/download/", views.download_batch_results, name="batch-download"),
    path("history/", views.history_view, name="history"),
    path("history/<int:record_id>/delete/", views.delete_prediction_record, name="history-delete"),
]
