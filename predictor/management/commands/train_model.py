"""Django management command to train, benchmark, and export crop ML models."""

from __future__ import annotations

from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from predictor.ml.pipeline import train_and_export
from predictor.services.inference import clear_artifact_cache


class Command(BaseCommand):
    help = "Train and benchmark crop recommendation models using a leakage-free pipeline."

    def add_arguments(self, parser) -> None:
        parser.add_argument(
            "--dataset",
            type=str,
            default=str(settings.DEFAULT_DATASET_PATH),
            help=(
                "Path to the CSV dataset "
                "(must contain N, P, K, temperature, humidity, ph, rainfall, label)."
            ),
        )
        parser.add_argument(
            "--artifact-dir",
            type=str,
            default=str(settings.ML_ARTIFACT_DIR),
            help="Directory where serialized model bundle and metrics JSON files are saved.",
        )
        parser.add_argument(
            "--cv-folds",
            type=int,
            default=5,
            help="Number of Stratified K-Fold cross-validation splits (default: 5).",
        )

    def handle(self, *args, **options) -> None:
        dataset_path = Path(options["dataset"])
        artifact_dir = Path(options["artifact_dir"])
        cv_folds = int(options["cv_folds"])

        self.stdout.write(f"Training crop recommendation pipeline from: {dataset_path}")
        try:
            metrics = train_and_export(
                dataset_path=dataset_path,
                artifact_dir=artifact_dir,
                cv_folds=cv_folds,
            )
        except Exception as exc:
            raise CommandError(f"Model training failed: {exc}") from exc

        clear_artifact_cache()

        audit = metrics["dataset_audit"]
        self.stdout.write(
            self.style.SUCCESS(
                f"Dataset audited: {audit['total_rows']} rows, {audit['num_classes']} crops, "
                f"{audit['total_missing_values']} missing numeric cells handled via median imputer."
            )
        )
        self.stdout.write("\nModel Benchmark (Stratified CV & Held-Out Test):")
        for row in metrics["model_comparison"]:
            self.stdout.write(
                f"  - {row['model_name']:<14} | "
                f"CV Acc: {row['cv_mean_accuracy']:.2f}% ± {row['cv_std_accuracy']:.2f}% | "
                f"Test Acc: {row['test_accuracy']:.2f}% | Macro F1: {row['macro_f1']:.2f}%"
            )

        selected = metrics["selected_metrics"]
        self.stdout.write(
            self.style.SUCCESS(
                f"\nSelected model: {metrics['selected_model']} "
                f"(Test Accuracy: {selected['test_accuracy']:.2f}%, "
                f"Macro F1: {selected['macro_f1']:.2f}%)"
            )
        )
        self.stdout.write(f"Artifacts saved to: {artifact_dir}")
