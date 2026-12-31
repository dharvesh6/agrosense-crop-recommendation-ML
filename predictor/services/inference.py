"""Cached ML inference, agronomic explainability, and batch prediction services."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from django.conf import settings

from predictor.constants import CROP_CATEGORIES, FEATURE_ORDER, FEATURE_SPEC_MAP, FEATURE_SPECS
from predictor.ml.pipeline import BUNDLE_FILENAME, METRICS_FILENAME, PROFILES_FILENAME


class ModelArtifactNotFoundError(RuntimeError):
    """Raised when serialized model artifacts have not been generated yet."""


COLUMN_ALIASES: dict[str, str] = {
    "n": "N",
    "nitrogen": "N",
    "p": "P",
    "phosphorus": "P",
    "phosphorous": "P",
    "k": "K",
    "potassium": "K",
    "temperature": "temperature",
    "temp": "temperature",
    "humidity": "humidity",
    "hum": "humidity",
    "relative_humidity": "humidity",
    "ph": "ph",
    "soil_ph": "ph",
    "rainfall": "rainfall",
    "rain": "rainfall",
}


def normalize_batch_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize whitespace, casing, and common agronomic aliases on batch CSV headers."""
    normalized = df.copy()
    cleaned_cols = [str(col).lstrip("\ufeff").strip() for col in normalized.columns]
    used_targets = set(cleaned_cols)
    renamed_cols: list[str] = []
    for col in cleaned_cols:
        lookup = col.lower().replace(" ", "_")
        canonical = COLUMN_ALIASES.get(lookup)
        if canonical and (canonical == col or canonical not in used_targets):
            renamed_cols.append(canonical)
            used_targets.add(canonical)
        else:
            renamed_cols.append(col)
    normalized.columns = renamed_cols
    return normalized


def _resolve_artifact_dir(artifact_dir: Path | None = None) -> Path:
    return Path(artifact_dir or settings.ML_ARTIFACT_DIR).resolve()


@lru_cache(maxsize=4)
def _load_bundle_cached(artifact_dir_str: str) -> dict[str, Any]:
    bundle_path = Path(artifact_dir_str) / BUNDLE_FILENAME
    if not bundle_path.exists():
        raise ModelArtifactNotFoundError(
            f"Model bundle not found at {bundle_path}. Run `python manage.py train_model` first."
        )
    return joblib.load(bundle_path)


@lru_cache(maxsize=8)
def _load_json_cached(artifact_dir_str: str, filename: str) -> dict[str, Any]:
    target = Path(artifact_dir_str) / filename
    if not target.exists():
        raise ModelArtifactNotFoundError(
            f"Artifact file not found at {target}. Run `python manage.py train_model` first."
        )
    return json.loads(target.read_text(encoding="utf-8"))


def clear_artifact_cache() -> None:
    """Clear in-memory cached model and metrics artifacts."""
    _load_bundle_cached.cache_clear()
    _load_json_cached.cache_clear()


def get_model_status(artifact_dir: Path | None = None) -> dict[str, Any]:
    """Return health and metadata summary for the active model bundle."""
    resolved = _resolve_artifact_dir(artifact_dir)
    bundle_path = resolved / BUNDLE_FILENAME
    if not bundle_path.exists():
        return {"model_loaded": False, "model_name": None, "trained_at": None}

    bundle = _load_bundle_cached(str(resolved))
    return {
        "model_loaded": True,
        "model_name": bundle["model_name"],
        "trained_at": bundle.get("trained_at"),
        "num_classes": len(bundle.get("classes", [])),
        "dataset_rows": bundle.get("dataset_rows"),
    }


def get_metrics(artifact_dir: Path | None = None) -> dict[str, Any] | None:
    """Load saved evaluation metrics JSON if present."""
    resolved = _resolve_artifact_dir(artifact_dir)
    if not (resolved / METRICS_FILENAME).exists():
        return None
    return _load_json_cached(str(resolved), METRICS_FILENAME)


def get_crop_profiles(artifact_dir: Path | None = None) -> dict[str, Any]:
    """Load per-crop agronomic feature distributions if present."""
    resolved = _resolve_artifact_dir(artifact_dir)
    if not (resolved / PROFILES_FILENAME).exists():
        return {}
    return _load_json_cached(str(resolved), PROFILES_FILENAME)


def _classify_feature_status(value: float, stats: dict[str, float]) -> tuple[str, str]:
    if stats["p25"] <= value <= stats["p75"]:
        return "optimal", "Within ideal interquartile range"
    if stats["min"] <= value <= stats["max"]:
        return "acceptable", "Within observed crop tolerance"
    if value < stats["min"]:
        return "low", f"Below typical minimum ({stats['min']})"
    return "high", f"Above typical maximum ({stats['max']})"


def analyze_feature_fit(
    features: dict[str, float],
    crop_name: str,
    profiles: dict[str, Any],
) -> list[dict[str, Any]]:
    """Compare submitted soil/climate inputs against ideal crop ranges."""
    crop_stats = profiles.get(crop_name, {})
    analysis: list[dict[str, Any]] = []

    for spec in FEATURE_SPECS:
        val = float(features[spec.name])
        stats = crop_stats.get(spec.name)
        if not stats:
            continue
        status, note = _classify_feature_status(val, stats)
        analysis.append(
            {
                "feature": spec.name,
                "label": spec.label,
                "unit": spec.unit,
                "submitted": round(val, 2),
                "ideal_min": stats["p25"],
                "ideal_median": stats["median"],
                "ideal_max": stats["p75"],
                "observed_min": stats["min"],
                "observed_max": stats["max"],
                "status": status,
                "note": note,
            }
        )
    return analysis


def _top_k_from_probabilities(
    probs: np.ndarray,
    label_encoder: Any,
    top_k: int,
) -> list[dict[str, Any]]:
    top_indices = np.argsort(probs)[::-1][:top_k]
    labels = label_encoder.inverse_transform(top_indices)
    return [
        {
            "crop": str(crop),
            "display_name": str(crop).title(),
            "category": CROP_CATEGORIES.get(str(crop), "Crop"),
            "probability": round(float(probs[idx] * 100.0), 2),
        }
        for idx, crop in zip(top_indices, labels, strict=True)
    ]


def predict_single(
    features: dict[str, float],
    top_k: int = 3,
    artifact_dir: Path | None = None,
) -> dict[str, Any]:
    """Run probabilistic crop prediction and agronomic fit analysis for one sample."""
    resolved = _resolve_artifact_dir(artifact_dir)
    bundle = _load_bundle_cached(str(resolved))
    profiles = get_crop_profiles(resolved)

    ordered_row = {name: float(features[name]) for name in FEATURE_ORDER}
    input_df = pd.DataFrame([ordered_row], columns=list(FEATURE_ORDER))

    pipeline = bundle["pipeline"]
    label_encoder = bundle["label_encoder"]
    probs = pipeline.predict_proba(input_df)[0]

    top_predictions = _top_k_from_probabilities(probs, label_encoder, top_k=top_k)
    best = top_predictions[0]
    feature_analysis = analyze_feature_fit(ordered_row, best["crop"], profiles)

    return {
        "predicted_crop": best["crop"],
        "display_name": best["display_name"],
        "category": best["category"],
        "confidence": best["probability"],
        "top_predictions": top_predictions,
        "feature_analysis": feature_analysis,
        "model_name": bundle["model_name"],
    }


def validate_batch_dataframe(df: pd.DataFrame) -> tuple[list[str], list[dict[str, Any]]]:
    """Validate batch CSV headers and per-row bounds while preserving imputer support."""
    missing_cols = [col for col in FEATURE_ORDER if col not in df.columns]
    if missing_cols:
        return missing_cols, []

    row_errors: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        errors_for_row: list[str] = []
        non_null_count = 0
        for col in FEATURE_ORDER:
            raw_val = row[col]
            if pd.isna(raw_val) or str(raw_val).strip() == "":
                continue
            non_null_count += 1
            try:
                num_val = float(raw_val)
            except (TypeError, ValueError):
                errors_for_row.append(f"{col}='{raw_val}' is not a valid number")
                continue

            spec = FEATURE_SPEC_MAP[col]
            if not math.isfinite(num_val) or not (spec.min_val <= num_val <= spec.max_val):
                errors_for_row.append(
                    f"{col}={num_val} outside [{spec.min_val}, {spec.max_val}]"
                )

        if non_null_count == 0:
            errors_for_row.append("Row has no numeric sensor values")

        row_errors.append(
            {
                "row_index": int(idx),
                "valid": len(errors_for_row) == 0,
                "errors": errors_for_row,
            }
        )
    return [], row_errors


def predict_batch(
    df: pd.DataFrame,
    artifact_dir: Path | None = None,
) -> dict[str, Any]:
    """Run batch inference on a DataFrame, imputing missing values and flagging invalid rows."""
    resolved = _resolve_artifact_dir(artifact_dir)
    bundle = _load_bundle_cached(str(resolved))
    pipeline = bundle["pipeline"]
    label_encoder = bundle["label_encoder"]

    df = normalize_batch_columns(df).reset_index(drop=True)
    missing_cols, validation_meta = validate_batch_dataframe(df)
    if missing_cols:
        cols = [str(c) for c in df.columns]
        preview = cols[:12]
        found = ", ".join(preview) if preview else "(none)"
        if len(cols) > 12:
            found += f" (+{len(cols) - 12} more)"
        raise ValueError(
            f"CSV is missing required feature columns: {', '.join(missing_cols)}. "
            f"Found columns: {found}"
        )

    valid_indices = [item["row_index"] for item in validation_meta if item["valid"]]
    results: list[dict[str, Any]] = []
    crop_counts: dict[str, int] = {}

    probs_by_index: dict[int, np.ndarray] = {}
    if valid_indices:
        valid_df = df.loc[valid_indices, list(FEATURE_ORDER)].copy()
        for col in FEATURE_ORDER:
            valid_df[col] = pd.to_numeric(valid_df[col], errors="coerce")
        batch_probs = pipeline.predict_proba(valid_df)
        for idx, probs in zip(valid_indices, batch_probs, strict=True):
            probs_by_index[idx] = probs

    for item in validation_meta:
        row_idx = item["row_index"]
        raw_row = df.loc[row_idx]
        input_snapshot = {
            col: (
                None
                if pd.isna(raw_row[col]) or str(raw_row[col]).strip() == ""
                else raw_row[col]
            )
            for col in FEATURE_ORDER
        }
        if not item["valid"]:
            results.append(
                {
                    "row_number": row_idx + 1,
                    "inputs": input_snapshot,
                    "status": "error",
                    "error": "; ".join(item["errors"]),
                    "predicted_crop": None,
                    "confidence": None,
                    "top_predictions": [],
                }
            )
            continue

        top_preds = _top_k_from_probabilities(probs_by_index[row_idx], label_encoder, top_k=3)
        best = top_preds[0]
        crop_counts[best["crop"]] = crop_counts.get(best["crop"], 0) + 1
        results.append(
            {
                "row_number": row_idx + 1,
                "inputs": input_snapshot,
                "status": "ok",
                "error": None,
                "predicted_crop": best["crop"],
                "display_name": best["display_name"],
                "confidence": best["probability"],
                "top_predictions": top_preds,
            }
        )

    return {
        "model_name": bundle["model_name"],
        "total_rows": len(results),
        "succeeded_rows": len(valid_indices),
        "failed_rows": len(results) - len(valid_indices),
        "summary_counts": dict(sorted(crop_counts.items(), key=lambda kv: kv[1], reverse=True)),
        "results": results,
    }
