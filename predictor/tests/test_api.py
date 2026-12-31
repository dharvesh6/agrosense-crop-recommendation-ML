"""API integration tests for DRF endpoints and OpenAPI docs."""

from __future__ import annotations

import tempfile
from pathlib import Path

from django.conf import settings
from django.test import override_settings
from rest_framework.test import APITestCase

from predictor.ml.pipeline import train_and_export
from predictor.models import BatchPredictionJob, PredictionRecord
from predictor.services.inference import clear_artifact_cache


class CropAPITests(APITestCase):
    """Verify v1 REST API endpoints, validation, and OpenAPI schema generation."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._temp_dir = tempfile.TemporaryDirectory()
        cls._artifact_dir = Path(cls._temp_dir.name)
        clear_artifact_cache()
        train_and_export(
            dataset_path=settings.DEFAULT_DATASET_PATH,
            artifact_dir=cls._artifact_dir,
            cv_folds=3,
        )

    @classmethod
    def tearDownClass(cls):
        clear_artifact_cache()
        cls._temp_dir.cleanup()
        super().tearDownClass()

    def test_health_and_metrics_endpoints(self):
        with override_settings(ML_ARTIFACT_DIR=self._artifact_dir):
            health = self.client.get("/api/v1/health/")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.data["status"], "ok")
            self.assertTrue(health.data["model_loaded"])

            metrics = self.client.get("/api/v1/metrics/")
            self.assertEqual(metrics.status_code, 200)
            self.assertIn("selected_model", metrics.data)

    def test_predict_endpoint_creates_audit_log_and_validates_bounds(self):
        with override_settings(ML_ARTIFACT_DIR=self._artifact_dir):
            resp = self.client.post(
                "/api/v1/predict/",
                data={
                    "N": 24,
                    "P": 130,
                    "K": 195,
                    "temperature": 30.0,
                    "humidity": 81.54,
                    "ph": 6.11,
                    "rainfall": 67.13,
                },
                format="json",
            )
            self.assertEqual(resp.status_code, 201)
            self.assertEqual(resp.data["predicted_crop"], "grapes")
            self.assertEqual(len(resp.data["top_predictions"]), 3)
            self.assertEqual(PredictionRecord.objects.count(), 1)
            self.assertEqual(PredictionRecord.objects.first().source, PredictionRecord.Source.API)

            invalid = self.client.post(
                "/api/v1/predict/",
                data={
                    "N": 24,
                    "P": 130,
                    "K": 195,
                    "temperature": 30.0,
                    "humidity": 150.0,  # > 100%
                    "ph": 6.11,
                    "rainfall": 67.13,
                },
                format="json",
            )
            self.assertEqual(invalid.status_code, 400)

    def test_batch_predict_history_and_swagger_docs(self):
        with override_settings(ML_ARTIFACT_DIR=self._artifact_dir):
            batch = self.client.post(
                "/api/v1/predict/batch/",
                data={
                    "samples": [
                        {
                            "N": 90,
                            "P": 42,
                            "K": 43,
                            "temperature": 20.88,
                            "humidity": 82.0,
                            "ph": 6.5,
                            "rainfall": 202.94,
                        }
                    ]
                },
                format="json",
            )
            self.assertEqual(batch.status_code, 200)
            self.assertEqual(batch.data["succeeded_rows"], 1)
            self.assertEqual(BatchPredictionJob.objects.count(), 1)

            non_finite = self.client.post(
                "/api/v1/predict/",
                data={
                    "N": "nan",
                    "P": 130,
                    "K": 195,
                    "temperature": 30.0,
                    "humidity": 81.54,
                    "ph": 6.11,
                    "rainfall": 67.13,
                },
                format="json",
            )
            self.assertEqual(non_finite.status_code, 400)

            history = self.client.get("/api/v1/history/")
            self.assertEqual(history.status_code, 200)

            schema = self.client.get("/api/schema/")
            self.assertEqual(schema.status_code, 200)
            schema_text = schema.content.decode("utf-8")
            self.assertNotIn("cookieAuth", schema_text)
            self.assertNotIn("basicAuth", schema_text)

            docs = self.client.get("/api/docs/")
            self.assertEqual(docs.status_code, 200)
