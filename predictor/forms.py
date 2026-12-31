"""Django forms for single-sample soil prediction and CSV batch upload."""

from __future__ import annotations

import math

from django import forms

from predictor.constants import FEATURE_SPECS


class FiniteFloatField(forms.FloatField):
    """FloatField that rejects NaN and Inf values before range checks."""

    def to_python(self, value):
        parsed = super().to_python(value)
        if parsed is not None and not math.isfinite(parsed):
            raise forms.ValidationError("Enter a valid finite number.")
        return parsed


class CropPredictionForm(forms.Form):
    """Validated input form generated dynamically from canonical FEATURE_SPECS."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        base_input_classes = (
            "w-full rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-sm "
            "text-slate-900 shadow-sm transition focus:border-emerald-500 focus:outline-none "
            "focus:ring-2 focus:ring-emerald-500/20"
        )
        for spec in FEATURE_SPECS:
            self.fields[spec.name] = FiniteFloatField(
                label=f"{spec.label} ({spec.unit})",
                min_value=spec.min_val,
                max_value=spec.max_val,
                required=True,
                help_text=f"{spec.description} Valid range: {spec.min_val} to {spec.max_val}.",
                widget=forms.NumberInput(
                    attrs={
                        "step": str(spec.step),
                        "min": str(spec.min_val),
                        "max": str(spec.max_val),
                        "placeholder": str(spec.placeholder),
                        "class": base_input_classes,
                        "id": f"id_{spec.name}",
                    }
                ),
            )

    def to_feature_dict(self) -> dict[str, float]:
        """Extract cleaned feature mapping in canonical order."""
        return {spec.name: float(self.cleaned_data[spec.name]) for spec in FEATURE_SPECS}


class BatchCSVUploadForm(forms.Form):
    """Validated CSV upload form for batch crop predictions."""

    MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB
    MAX_ROWS = 10000

    csv_file = forms.FileField(
        label="Soil & Climate CSV File",
        help_text=(
            "Upload a .csv containing columns: N, P, K, temperature, humidity, ph, rainfall "
            "(max 5 MB, up to 10,000 rows)."
        ),
    )

    def clean_csv_file(self):
        uploaded = self.cleaned_data["csv_file"]
        if not uploaded.name.lower().endswith(".csv"):
            raise forms.ValidationError("Please upload a valid .csv file.")
        if uploaded.size > self.MAX_FILE_SIZE_BYTES:
            raise forms.ValidationError("CSV file must be 5 MB or smaller.")
        return uploaded
