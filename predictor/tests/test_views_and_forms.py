"""Integration tests for Django Web UI views, forms, batch CSV, and history."""

from __future__ import annotations

import csv
import io
import tempfile
from pathlib import Path

from django.conf import settings
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse

from predictor.ml.pipeline import train_and_export
from predictor.models import BatchPredictionJob, PredictionRecord
from predictor.services.inference import clear_artifact_cache


class WebUITests(TestCase):
    """Verify UI pages, form validation, batch upload/download, and history."""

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

    def test_index_get_and_valid_prediction_post(self):
        with override_settings(ML_ARTIFACT_DIR=self._artifact_dir):
            get_resp = self.client.get(reverse("predictor:index"))
            self.assertEqual(get_resp.status_code, 200)

            post_resp = self.client.post(
                reverse("predictor:index"),
                data={
                    "N": 90,
                    "P": 42,
                    "K": 43,
                    "temperature": 20.88,
                    "humidity": 82.0,
                    "ph": 6.5,
                    "rainfall": 202.94,
                },
            )
            self.assertEqual(post_resp.status_code, 200)
            self.assertContains(post_resp, "Rice")
            self.assertEqual(PredictionRecord.objects.count(), 1)
            self.assertEqual(PredictionRecord.objects.first().source, PredictionRecord.Source.UI)

    def test_index_rejects_out_of_range_ph(self):
        with override_settings(ML_ARTIFACT_DIR=self._artifact_dir):
            resp = self.client.post(
                reverse("predictor:index"),
                data={
                    "N": 90,
                    "P": 42,
                    "K": 43,
                    "temperature": 20.88,
                    "humidity": 82.0,
                    "ph": 19.5,
                    "rainfall": 202.94,
                },
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(PredictionRecord.objects.count(), 0)
            self.assertFormError(
                resp.context["form"],
                "ph",
                "Ensure this value is less than or equal to 14.0.",
            )

    def test_dashboard_view(self):
        with override_settings(ML_ARTIFACT_DIR=self._artifact_dir):
            resp = self.client.get(reverse("predictor:dashboard"))
            self.assertEqual(resp.status_code, 200)
            self.assertContains(resp, "Model Benchmark Comparison")

    def test_batch_sample_upload_and_download(self):
        with override_settings(ML_ARTIFACT_DIR=self._artifact_dir):
            sample_resp = self.client.get(reverse("predictor:batch-sample"))
            self.assertEqual(sample_resp.status_code, 200)
            self.assertIn("text/csv", sample_resp["Content-Type"])

            upload = SimpleUploadedFile(
                "plots.csv",
                sample_resp.content,
                content_type="text/csv",
            )
            post_resp = self.client.post(reverse("predictor:batch"), {"csv_file": upload})
            self.assertEqual(post_resp.status_code, 200)
            self.assertEqual(BatchPredictionJob.objects.count(), 1)

            dl_resp = self.client.get(reverse("predictor:batch-download"))
            self.assertEqual(dl_resp.status_code, 200)
            self.assertIn("predicted_crop", dl_resp.content.decode("utf-8"))

    def test_batch_accepts_full_dirty_dataset_2200_rows(self):
        with override_settings(ML_ARTIFACT_DIR=self._artifact_dir):
            csv_bytes = settings.DEFAULT_DATASET_PATH.read_bytes()
            upload = SimpleUploadedFile(
                "dirtydataset.csv",
                csv_bytes,
                content_type="text/csv",
            )
            post_resp = self.client.post(reverse("predictor:batch"), {"csv_file": upload})
            self.assertEqual(post_resp.status_code, 200)
            self.assertContains(post_resp, "2200 succeeded")

            dl_resp = self.client.get(reverse("predictor:batch-download"))
            self.assertEqual(dl_resp.status_code, 200)
            lines = dl_resp.content.decode("utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2201)

    def test_history_filter_export_and_delete(self):
        with override_settings(ML_ARTIFACT_DIR=self._artifact_dir):
            self.client.post(
                reverse("predictor:index"),
                data={
                    "N": 40,
                    "P": 72,
                    "K": 77,
                    "temperature": 17.02,
                    "humidity": 16.99,
                    "ph": 7.49,
                    "rainfall": 88.55,
                },
            )
            record = PredictionRecord.objects.first()
            hist_resp = self.client.get(
                reverse("predictor:history"),
                {"crop": record.predicted_crop},
            )
            self.assertEqual(hist_resp.status_code, 200)
            self.assertContains(hist_resp, record.predicted_crop)
            self.assertContains(hist_resp, "Web UI")
            self.assertContains(hist_resp, "REST API")
            self.assertNotContains(hist_resp, 'value="batch"')

            csv_resp = self.client.get(reverse("predictor:history"), {"export": "csv"})
            self.assertEqual(csv_resp.status_code, 200)
            self.assertIn(record.predicted_crop, csv_resp.content.decode("utf-8"))

            del_resp = self.client.post(
                reverse("predictor:history-delete", args=[record.id]),
            )
            self.assertEqual(del_resp.status_code, 302)
            self.assertEqual(PredictionRecord.objects.count(), 0)

    def test_single_form_rejects_nan_and_inf(self):
        with override_settings(ML_ARTIFACT_DIR=self._artifact_dir):
            resp = self.client.post(
                reverse("predictor:index"),
                data={
                    "N": "nan",
                    "P": 42,
                    "K": 43,
                    "temperature": 20.88,
                    "humidity": 82.0,
                    "ph": 6.5,
                    "rainfall": 202.94,
                },
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(PredictionRecord.objects.count(), 0)
            self.assertFormError(
                resp.context["form"],
                "N",
                "Enter a valid finite number.",
            )

    def test_batch_handles_cp1252_and_clears_stale_download_on_error(self):
        with override_settings(ML_ARTIFACT_DIR=self._artifact_dir):
            good_csv = (
                "N,P,K,temperature,humidity,ph,rainfall\n"
                "90,42,43,20.88,82.0,6.5,202.94\n"
            ).encode("cp1252")
            good_upload = SimpleUploadedFile("good.csv", good_csv, content_type="text/csv")
            ok_resp = self.client.post(reverse("predictor:batch"), {"csv_file": good_upload})
            self.assertEqual(ok_resp.status_code, 200)
            self.assertTrue(ok_resp.context["has_download"])

            bad_csv = b"wrong_a,wrong_b\n1,2\n"
            bad_upload = SimpleUploadedFile("bad.csv", bad_csv, content_type="text/csv")
            err_resp = self.client.post(reverse("predictor:batch"), {"csv_file": bad_upload})
            self.assertEqual(err_resp.status_code, 200)
            self.assertFalse(err_resp.context["has_download"])

            dl_resp = self.client.get(reverse("predictor:batch-download"))
            self.assertEqual(dl_resp.status_code, 302)

    def test_history_export_csv_respects_filters_and_roundtrips_to_batch(self):
        with override_settings(ML_ARTIFACT_DIR=self._artifact_dir):
            samples = [
                ("ui", 90, 42, 43, 20.88, 82.0, 6.5, 202.94),
                ("api", 90, 42, 43, 20.88, 82.0, 6.5, 202.94),
                ("api", 91, 21, 26, 26.33, 57.36, 7.26, 191.65),
                ("ui", 40, 72, 77, 17.02, 16.99, 7.49, 88.55),
            ]
            for src, n, p, k, temp, hum, ph, rain in samples:
                if src == "ui":
                    self.client.post(
                        reverse("predictor:index"),
                        data={
                            "N": n,
                            "P": p,
                            "K": k,
                            "temperature": temp,
                            "humidity": hum,
                            "ph": ph,
                            "rainfall": rain,
                        },
                    )
                else:
                    self.client.post(
                        "/api/v1/predict/",
                        data={
                            "N": n,
                            "P": p,
                            "K": k,
                            "temperature": temp,
                            "humidity": hum,
                            "ph": ph,
                            "rainfall": rain,
                        },
                        content_type="application/json",
                    )

            def _fetch_rows(params):
                resp = self.client.get(reverse("predictor:history"), {**params, "export": "csv"})
                self.assertEqual(resp.status_code, 200)
                self.assertIn("text/csv", resp["Content-Type"])
                text = resp.content.decode("utf-8")
                reader = csv.DictReader(io.StringIO(text))
                return text, reader.fieldnames, list(reader)

            expected_cols = [
                "id",
                "created_at",
                "source",
                "model_name",
                "N",
                "P",
                "K",
                "temperature",
                "humidity",
                "ph",
                "rainfall",
                "predicted_crop",
                "confidence_pct",
            ]
            all_csv, cols, all_rows = _fetch_rows({})
            self.assertEqual(cols, expected_cols)
            self.assertEqual(len(all_rows), 4)

            _, _, rice_rows = _fetch_rows({"crop": "rice"})
            self.assertEqual(len(rice_rows), 2)
            self.assertTrue(all(r["predicted_crop"] == "rice" for r in rice_rows))

            _, _, api_rows = _fetch_rows({"source": "api"})
            self.assertEqual(len(api_rows), 2)
            self.assertTrue(all(r["source"] == "api" for r in api_rows))

            _, _, combo_rows = _fetch_rows({"crop": "rice", "source": "api"})
            self.assertEqual(len(combo_rows), 1)
            self.assertEqual(combo_rows[0]["predicted_crop"], "rice")
            self.assertEqual(combo_rows[0]["source"], "api")

            _, empty_cols, empty_rows = _fetch_rows({"crop": "apple", "source": "api"})
            self.assertEqual(empty_cols, expected_cols)
            self.assertEqual(empty_rows, [])

            # Round-trip exported history CSV back into Batch CSV upload
            roundtrip = SimpleUploadedFile(
                "prediction_history.csv",
                all_csv.encode("utf-8"),
                content_type="text/csv",
            )
            rt_resp = self.client.post(reverse("predictor:batch"), {"csv_file": roundtrip})
            self.assertEqual(rt_resp.status_code, 200)
            self.assertEqual(rt_resp.context["batch_result"]["succeeded_rows"], 4)
            self.assertEqual(rt_resp.context["batch_result"]["failed_rows"], 0)

    def test_batch_multiple_csv_formats_and_mixed_rows(self):
        with override_settings(ML_ARTIFACT_DIR=self._artifact_dir):
            # 1) Semicolon-delimited with alias headers + mixed valid/missing/invalid rows
            semi_csv = (
                b"nitrogen;phosphorus;potassium;temp;hum;soil_ph;rain\n"
                b"90;42;43;20.88;82.0;6.5;202.94\n"
                b";46;42;23.98;81.45;7.5;250.08\n"
                b"40;72;77;17.02;16.99;-1.0;88.55\n"
                b"abc;42;43;20.88;82.0;6.5;202.94\n"
                b";;;;;;\n"
            )
            semi_upload = SimpleUploadedFile("semi_plots.csv", semi_csv, content_type="text/csv")
            semi_resp = self.client.post(reverse("predictor:batch"), {"csv_file": semi_upload})
            self.assertEqual(semi_resp.status_code, 200)
            result = semi_resp.context["batch_result"]
            self.assertEqual(result["total_rows"], 5)
            self.assertEqual(result["succeeded_rows"], 2)
            self.assertEqual(result["failed_rows"], 3)

            dl = self.client.get(reverse("predictor:batch-download"))
            self.assertEqual(dl.status_code, 200)
            parsed = list(csv.DictReader(io.StringIO(dl.content.decode("utf-8"))))
            self.assertEqual(len(parsed), 5)
            self.assertEqual(parsed[0]["status"], "ok")
            self.assertEqual(parsed[1]["status"], "ok")
            self.assertEqual(parsed[2]["status"], "error")
            self.assertEqual(parsed[3]["status"], "error")
            self.assertEqual(parsed[4]["status"], "error")

            # 2) Tab-delimited CSV with multiple missing numeric cells
            tsv_bytes = (
                b"N\tP\tK\ttemperature\thumidity\tph\trainfall\n"
                b"90\t42\t43\t20.88\t\t6.5\t\n"
            )
            tsv_upload = SimpleUploadedFile("tab_plots.csv", tsv_bytes, content_type="text/csv")
            tsv_resp = self.client.post(reverse("predictor:batch"), {"csv_file": tsv_upload})
            self.assertEqual(tsv_resp.status_code, 200)
            self.assertEqual(tsv_resp.context["batch_result"]["succeeded_rows"], 1)

            # 3) Header-only CSV (0 data rows)
            header_only = SimpleUploadedFile(
                "empty_rows.csv",
                b"N,P,K,temperature,humidity,ph,rainfall\n",
                content_type="text/csv",
            )
            empty_resp = self.client.post(reverse("predictor:batch"), {"csv_file": header_only})
            self.assertEqual(empty_resp.status_code, 200)
            self.assertContains(empty_resp, "no data rows")

            # 4) Completely empty 0-byte CSV file
            zero_bytes = SimpleUploadedFile("blank.csv", b"", content_type="text/csv")
            zero_resp = self.client.post(reverse("predictor:batch"), {"csv_file": zero_bytes})
            self.assertEqual(zero_resp.status_code, 200)
            self.assertIsNone(zero_resp.context["batch_result"])
