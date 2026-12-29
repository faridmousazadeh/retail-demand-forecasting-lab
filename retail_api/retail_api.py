"""Local, reproducible HTTP inference for a published retail forecast artifact.

The estimator is implemented from the exported sklearn GradientBoostingRegressor
tree arrays. It is not a third-party hosted service or live inventory feed. The
forecast is one item/SKU's daily observed demand units, conditional on supplied
lag/calendar features; it is not an inventory or revenue guarantee.
"""
from __future__ import annotations

from bisect import bisect_right
import hashlib
import json
import math
import os
import struct
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

MAX_ARTIFACT_BYTES = 40_000_000
MAX_DATA_BYTES = 25_000_000
MAX_FEATURE_VALUE = 10_000_000
EXPECTED_FEATURES = [
    "sku_index", "day_of_week", "month", "day_of_month",
    "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28", "rolling_std_7", "rolling_std_28",
]
Finite = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Nonnegative = Annotated[float, Field(strict=True, ge=0, le=MAX_FEATURE_VALUE, allow_inf_nan=False)]
StrictInt = Annotated[int, Field(strict=True)]


class Provenance(BaseModel):
    model_config = ConfigDict(extra="allow")
    source: str = Field(min_length=1)
    description: str = Field(min_length=1)


class TreeArrays(BaseModel):
    model_config = ConfigDict(extra="forbid")
    children_left: list[StrictInt] = Field(min_length=1, max_length=100_000)
    children_right: list[StrictInt] = Field(min_length=1, max_length=100_000)
    feature: list[StrictInt] = Field(min_length=1, max_length=100_000)
    threshold: list[Finite] = Field(min_length=1, max_length=100_000)
    value: list[Finite] = Field(min_length=1, max_length=100_000)

    @model_validator(mode="after")
    def valid_tree(self) -> "TreeArrays":
        n = len(self.children_left)
        if not all(len(x) == n for x in (self.children_right, self.feature, self.threshold, self.value)):
            raise ValueError("Tree arrays must have equal lengths.")
        visited: set[int] = set()
        stack = [0]
        while stack:
            i = stack.pop()
            if i in visited or not 0 <= i < n:
                raise ValueError("Tree must be acyclic and connected.")
            visited.add(i)
            left, right = self.children_left[i], self.children_right[i]
            if left == right == -1:
                if self.feature[i] != -2:
                    raise ValueError("A leaf must have feature sentinel -2.")
            else:
                if not (0 <= left < n and 0 <= right < n and left != right):
                    raise ValueError("A split requires two distinct child nodes.")
                if not 0 <= self.feature[i] < len(EXPECTED_FEATURES):
                    raise ValueError("Invalid split feature.")
                stack.extend((left, right))
        if len(visited) != n:
            raise ValueError("Tree contains unreachable nodes.")
        return self


class ModelArtifact(BaseModel):
    model_config = ConfigDict(extra="allow")
    schema_version: Literal[1]
    model_type: Literal["gradient_boosting_regressor"]
    feature_names: list[str]
    initial_prediction: Finite
    learning_rate: Annotated[float, Field(strict=True, gt=0, le=10, allow_inf_nan=False)]
    trees: list[TreeArrays] = Field(min_length=1, max_length=1_000)
    provenance: Provenance
    known_sku_indices: list[Annotated[int, Field(strict=True, ge=0, le=1_000_000)]] | None = None

    @model_validator(mode="after")
    def supported_contract(self) -> "ModelArtifact":
        if self.feature_names != EXPECTED_FEATURES:
            raise ValueError("Feature order differs from the published contract.")
        if self.known_sku_indices is not None:
            if not self.known_sku_indices or len(set(self.known_sku_indices)) != len(self.known_sku_indices):
                raise ValueError("Known SKU indices must be nonempty and unique.")
        return self


class PredictInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: list[Nonnegative] = Field(min_length=len(EXPECTED_FEATURES), max_length=len(EXPECTED_FEATURES))


class ReplayRow(BaseModel):
    model_config = ConfigDict(extra="allow")
    date: str
    sku_index: Annotated[int, Field(strict=True, ge=0, le=1_000_000)]
    features: list[Nonnegative] = Field(min_length=len(EXPECTED_FEATURES), max_length=len(EXPECTED_FEATURES))
    actual: Nonnegative
    prediction: Nonnegative
    baseline: Nonnegative | None = None

    @model_validator(mode="after")
    def consistent_metadata(self) -> "ReplayRow":
        d = date.fromisoformat(self.date)
        if d.isoformat() != self.date:
            raise ValueError("Date must be YYYY-MM-DD.")
        if self.features[:4] != [self.sku_index, d.weekday(), d.month, d.day]:
            raise ValueError("SKU and calendar feature metadata do not match the recorded date.")
        return self


class ReplayData(BaseModel):
    model_config = ConfigDict(extra="allow")
    schema_version: Literal[1]
    provenance: Provenance
    rows: list[ReplayRow]

    @model_validator(mode="after")
    def unique_rows(self) -> "ReplayData":
        if len({(row.date, row.sku_index) for row in self.rows}) != len(self.rows):
            raise ValueError("Duplicate date and SKU records.")
        return self


class MetricsData(BaseModel):
    model_config = ConfigDict(extra="allow")
    evaluation: dict
    provenance: Provenance


def find_data_dir() -> Path:
    configured = os.environ.get("RETAIL_DATA_DIR")
    if configured:
        return Path(configured)
    for path in Path(__file__).resolve().parents:
        candidate = path / "docs" / "data"
        if candidate.is_dir():
            return candidate
    return Path(__file__).resolve().parent / "data"


def read_bytes(path: Path, limit: int) -> bytes:
    with path.open("rb") as handle:
        content = handle.read(limit + 1)
    if len(content) > limit:
        raise ValueError("Local data file exceeds supported size limit.")
    return content


def validate_file(path: Path, cls):
    try:
        return cls.model_validate_json(read_bytes(path, MAX_DATA_BYTES))
    except (OSError, ValueError, ValidationError):
        raise HTTPException(status_code=503, detail=f"The {path.stem} snapshot is unavailable or invalid.")


@dataclass(frozen=True)
class LoadedModel:
    artifact: ModelArtifact
    sha256: str
    known_skus: frozenset[int] | None


def load_model(path: Path) -> LoadedModel:
    try:
        content = read_bytes(path, MAX_ARTIFACT_BYTES)
        artifact = ModelArtifact.model_validate_json(content)
        known = None if artifact.known_sku_indices is None else frozenset(artifact.known_sku_indices)
        if known is None and isinstance(artifact.model_extra.get("sku_metadata"), list):
            sku_metadata = artifact.model_extra["sku_metadata"]
            indices = [record.get("sku_index") for record in sku_metadata if isinstance(record, dict)]
            if not indices or len(indices) != len(sku_metadata) or any(
                type(index) is not int or not 0 <= index <= 1_000_000 for index in indices
            ) or len(indices) != len(set(indices)):
                raise ValueError("Invalid declared SKU metadata.")
            known = frozenset(indices)
        return LoadedModel(artifact, hashlib.sha256(content).hexdigest(), known)
    except (OSError, ValueError, ValidationError) as exc:
        raise HTTPException(status_code=503, detail="The exported forecasting model is unavailable or invalid.") from exc


def validate_features(features: list[float], known_skus: frozenset[int] | None = None) -> list[float]:
    if len(features) != len(EXPECTED_FEATURES) or any(
        isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x)
        or x < 0 or x > MAX_FEATURE_VALUE for x in features
    ):
        raise ValueError("Expected 12 finite nonnegative feature values in the published order.")
    ranges = ((0, 1_000_000), (0, 6), (1, 12), (1, 31))
    for x, (lo, hi) in zip(features[:4], ranges):
        if not float(x).is_integer() or not lo <= x <= hi:
            raise ValueError("SKU and calendar fields must be integers in their documented ranges.")
    if any(not float(x).is_integer() for x in features[4:8]):
        raise ValueError("Lag features must be whole-number observed unit counts.")
    if known_skus is not None and int(features[0]) not in known_skus:
        raise ValueError("SKU index was not present in the model's declared SKU domain.")
    # sklearn tree predictors convert feature inputs to float32 before a
    # float64 threshold comparison. Match that conversion in pure Python.
    return [struct.unpack("!f", struct.pack("!f", float(x)))[0] for x in features]


def predict_vector(model: LoadedModel, features: list[float]) -> float:
    x = validate_features(features, model.known_skus)
    artifact = model.artifact
    y = artifact.initial_prediction
    for tree in artifact.trees:
        node = 0
        while tree.children_left[node] != -1:
            node = (tree.children_left[node] if x[tree.feature[node]] <= tree.threshold[node]
                    else tree.children_right[node])
        y += artifact.learning_rate * tree.value[node]
    if not math.isfinite(y):
        raise ValueError("The exported tree model produced a nonfinite value.")
    return max(0.0, y)


def error_summary(pairs: list[tuple[float, float]], total: int) -> dict:
    n = len(pairs)
    actual_total = math.fsum(actual for actual, _ in pairs)
    errors = [prediction - actual for actual, prediction in pairs]
    abs_error = math.fsum(abs(err) for err in errors)
    return {
        "status": "available" if n else "unavailable",
        "paired_observations": n,
        "total_observations": total,
        "coverage_pct": 100 * n / total if total else None,
        "mae": abs_error / n if n else None,
        "rmse": math.sqrt(math.fsum(err * err for err in errors) / n) if n else None,
        "mean_signed_error": math.fsum(errors) / n if n else None,
        "wape_pct": 100 * abs_error / actual_total if actual_total > 0 else None,
    }


def summarize_feature_ranges(rows: list[ReplayRow]) -> dict:
    if not rows:
        return {}
    return {
        name: {
            "minimum": min(row.features[i] for row in rows),
            "maximum": max(row.features[i] for row in rows),
            "mean": math.fsum(row.features[i] for row in rows) / len(rows),
        }
        for i, name in enumerate(EXPECTED_FEATURES)
    }


def training_shift_diagnostics(rows: list[ReplayRow], reference: object) -> dict:
    """Descriptive, historical comparisons, not a formal drift test.

    Integer SKU IDs and calendar dimensions are categorical/cyclic, so mean
    comparisons are deliberately restricted to lag and rolling features.
    """
    if not rows or not isinstance(reference, dict):
        return {"status": "unavailable", "features": {}}
    diagnostics = {}
    for i, name in enumerate(EXPECTED_FEATURES[4:], start=4):
        summary = reference.get(name)
        if not isinstance(summary, dict):
            continue
        fields = [summary.get(k) for k in ("mean", "std", "min", "max")]
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in fields):
            continue
        train_mean, train_std, train_min, train_max = fields
        if not (train_std >= 0 and train_min <= train_mean <= train_max):
            continue
        values = [row.features[i] for row in rows]
        sample_mean = math.fsum(values) / len(values)
        outside_range = sum(v < train_min or v > train_max for v in values)
        standardized_shift = (sample_mean - train_mean) / train_std if train_std else None
        diagnostics[name] = {
            "sample_mean": sample_mean,
            "train_mean": train_mean,
            "train_std": train_std,
            "train_min": train_min,
            "train_max": train_max,
            "standardized_mean_difference": standardized_shift,
            "outside_training_range_count": outside_range,
            "outside_training_range_pct": 100 * outside_range / len(values),
        }
    return {
        "status": "descriptive_historical_comparison" if diagnostics else "unavailable",
        "features": diagnostics,
        "note": "Sample means and range excursions versus training features; no formal statistical drift detection or live observations.",
    }


def verify_historical_psi(rows: list[ReplayRow], monitoring: object) -> dict:
    """Recompute holdout bins and PSI using published training-reference counts.

    Only test bins can be reproduced from public replay rows. The reference
    counts and cutpoints are immutable reported summaries from fit data.
    """
    if not isinstance(monitoring, dict) or not isinstance(monitoring.get("feature_drift"), list):
        return {"status": "unavailable", "features": []}
    drift = monitoring["feature_drift"]
    diagnostics = []
    seen = set()
    try:
        for record in drift:
            name = record["feature"]
            if name not in EXPECTED_FEATURES or name in seen:
                raise ValueError("Invalid/duplicate reference feature.")
            seen.add(name)
            i = EXPECTED_FEATURES.index(name)
            cuts = record["cutpoints"]
            ref_counts = record["reference_counts"]
            test_counts = record["test_counts"]
            if not (isinstance(cuts, list) and isinstance(ref_counts, list) and isinstance(test_counts, list)
                    and len(ref_counts) == len(test_counts) == len(cuts) + 1
                    and all(type(x) in (int, float) and math.isfinite(x) for x in cuts)
                    and all(left < right for left, right in zip(cuts, cuts[1:]))
                    and all(type(x) is int and x >= 0 for x in ref_counts + test_counts)):
                raise ValueError("Malformed reference cutpoints or counts.")
            reference_rows = sum(ref_counts)
            if reference_rows <= 0 or reference_rows != record["reference_rows"]:
                raise ValueError("Reference count mismatch.")
            if sum(test_counts) != len(rows) or record["test_rows"] != len(rows):
                raise ValueError("Historical replay count mismatch.")
            values = [struct.unpack("!f", struct.pack("!f", row.features[i]))[0] for row in rows]
            calculated = [0] * len(test_counts)
            for x in values:
                calculated[bisect_right(cuts, x)] += 1
            if calculated != test_counts:
                raise ValueError("Historical feature bins do not match replay.")
            bins = len(ref_counts)
            rp = [(count + 0.5) / (reference_rows + 0.5 * bins) for count in ref_counts]
            tp = [(count + 0.5) / (len(rows) + 0.5 * bins) for count in calculated]
            psi = math.fsum((test - ref) * math.log(test / ref) for test, ref in zip(tp, rp))
            if not math.isclose(psi, record["psi"], rel_tol=1e-9, abs_tol=1e-10):
                raise ValueError("Historical PSI calculation mismatch.")
            diagnostics.append({
                "feature": name,
                "psi": psi,
                "reference_rows": reference_rows,
                "test_rows": len(rows),
                "reference_counts": ref_counts,
                "test_counts": calculated,
                "cutpoints": cuts,
            })
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise HTTPException(status_code=503, detail="Historical PSI summary does not match the published replay.") from exc
    return {
        "status": "verified_historical_shift_snapshot" if diagnostics else "unavailable",
        "features": diagnostics,
        "method": monitoring.get("psi_method"),
        "note": "Reference-fit histograms are reported summaries; holdout bins and PSI were independently replayed. Calendar distributions change naturally with chronological periods. No live drift or alarm is assessed.",
    }


def create_app(data_dir: Path | None = None) -> FastAPI:
    data_dir = data_dir or find_data_dir()
    app = FastAPI(
        title="Retail Demand Forecast — Local Inference API",
        version="1.0.0",
        description="Actual inference with a published trained tree artifact, historical evaluation and replay-sample diagnostics. No live inventory feed or hosted production SLA.",
    )

    @lru_cache(maxsize=1)
    def active_model() -> LoadedModel:
        # An individual process retains the exact loaded artifact; restart
        # deliberately for a new model version.
        return load_model(data_dir / "model.json")

    @app.get("/health")
    @app.get("/v1/health", include_in_schema=False)
    def health():
        model = active_model()
        return {
            "status": "ok",
            "scope": "local_model_inference",
            "model_type": model.artifact.model_type,
            "artifact_sha256": model.sha256,
            "feature_names": model.artifact.feature_names,
            "trained_model_served": True,
            "live_feed": False,
            "known_sku_domain": model.known_skus is not None,
        }

    @app.post("/predict")
    @app.post("/v1/predict", include_in_schema=False)
    def predict(body: PredictInput):
        model = active_model()
        try:
            prediction = predict_vector(model, body.features)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "prediction": prediction,
            "model_type": model.artifact.model_type,
            "artifact_sha256": model.sha256,
            "scope": "trained_model_inference",
            "unit": "daily units",
            "live_feed": False,
            "sku_domain_verified": model.known_skus is not None,
            "note": "Forecast conditional on supplied SKU, calendar and historical demand features; not an inventory or revenue guarantee.",
        }

    @app.get("/metrics")
    @app.get("/v1/metrics", include_in_schema=False)
    def metrics():
        data = validate_file(data_dir / "metrics.json", MetricsData)
        result = data.model_dump(mode="json")
        result.update({"scope": "historical_evaluation_snapshot", "live_feed": False})
        return result

    @app.get("/monitoring")
    @app.get("/v1/monitoring", include_in_schema=False)
    def monitoring():
        model = active_model()
        try:
            data = validate_file(data_dir / "replay.json", ReplayData)
        except HTTPException:
            data = None
        if not data or not data.rows:
            return {
                "scope": "historical_sample_diagnostics",
                "artifact_sha256": model.sha256,
                "sample_status": "unavailable",
                "sample_observations": 0,
                "parity": {"status": "unavailable", "checked": 0, "mismatches": 0},
                "models": {"trained": error_summary([], 0), "baseline": error_summary([], 0)},
                "feature_ranges": {},
                "feature_shift_diagnostics": {"status": "unavailable", "features": {}},
                "historical_psi": {"status": "unavailable", "features": []},
                "monthly": [],
                "by_sku": [],
                "drift_status": "not_assessed",
                "live_feed": False,
            }
        rows = data.rows
        predictions = []
        max_difference = 0.0
        mismatches = 0
        for row in rows:
            try:
                predicted = predict_vector(model, row.features)
            except ValueError as exc:
                raise HTTPException(status_code=503, detail="Replay features are outside the published model contract.") from exc
            max_difference = max(max_difference, abs(predicted - row.prediction))
            if not math.isclose(predicted, row.prediction, rel_tol=1e-9, abs_tol=1e-8):
                mismatches += 1
            predictions.append((row.actual, predicted))
        # A snapshot mismatching the actual loaded artifact is a data/model
        # mismatch, not a basis for reporting validated sample diagnostics.
        if mismatches:
            raise HTTPException(status_code=503, detail="Replay predictions do not match the exported model artifact.")
        reference = model.artifact.model_extra.get("training_reference")
        reported_monitoring = None
        try:
            metrics_data = validate_file(data_dir / "metrics.json", MetricsData)
            if reference is None:
                reference = metrics_data.model_extra.get("training_reference")
            reported_monitoring = metrics_data.model_extra.get("monitoring")
        except HTTPException:
            pass
        def grouped_summary(key):
            grouped = {}
            for row, actual_prediction in zip(rows, predictions):
                groups = grouped.setdefault(key(row), {"trained": [], "baseline": []})
                groups["trained"].append(actual_prediction)
                if row.baseline is not None:
                    groups["baseline"].append((row.actual, row.baseline))
            return [(k, {name: error_summary(pairs, len(v["trained"])) for name, pairs in v.items()})
                    for k, v in sorted(grouped.items())]

        return {
            "scope": "historical_sample_diagnostics",
            "artifact_sha256": model.sha256,
            "sample_status": "available",
            "sample_observations": len(rows),
            "sample_start": min(row.date for row in rows),
            "sample_end": max(row.date for row in rows),
            "sample_unique_skus": len({row.sku_index for row in rows}),
            "provenance": data.provenance.model_dump(mode="json"),
            "parity": {
                "status": "pass",
                "checked": len(rows),
                "mismatches": mismatches,
                "max_absolute_difference": max_difference,
                "relative_tolerance": 1e-9,
                "absolute_tolerance": 1e-8,
            },
            "models": {
                "trained": error_summary(predictions, len(rows)),
                "baseline": error_summary([(row.actual, row.baseline) for row in rows if row.baseline is not None], len(rows)),
            },
            "feature_ranges": summarize_feature_ranges(rows),
            "feature_shift_diagnostics": training_shift_diagnostics(rows, reference),
            "historical_psi": verify_historical_psi(rows, reported_monitoring),
            "monthly": [{"period": period, **data} for period, data in grouped_summary(lambda row: row.date[:7])],
            "by_sku": [{"sku_index": index, **data} for index, data in grouped_summary(lambda row: row.sku_index)],
            "drift_status": "not_assessed",
            "live_feed": False,
            "note": "Diagnostics use the published historical sample; not aggregate holdout metrics, production drift or SLA monitoring.",
        }

    return app


app = create_app()
