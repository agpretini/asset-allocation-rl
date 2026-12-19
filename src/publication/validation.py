"""Dependency-free checks shared by export and release preparation/activation."""

import calendar
import json
import math
import re
from datetime import date, datetime
from pathlib import Path

DATA_FILES = {
    "prediction": "prediction.json",
    "holdout": "holdout.json",
    "equity_curves": "equity-curves.json",
}
FILES = ("manifest.json", *DATA_FILES.values())
ASSETS = {"arg", "ced", "sp500", "gold"}
STRATEGIES = {
    "model_b",
    "sp500",
    "sp500_gold_50_50",
    "equal_weight",
    "momentum",
    "inverse_volatility",
}
METRICS = (
    "cagr",
    "volatility",
    "sharpe",
    "sortino",
    "maximum_drawdown",
    "average_turnover",
)


def is_release_id(value: object) -> bool:
    """Accept only the portable IDs produced by the existing exporter."""
    return (
        isinstance(value, str)
        and re.fullmatch(r"[0-9]{8}T[0-9]{6}_[0-9a-f]{8}", value) is not None
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_publication(
    manifest: dict, prediction: dict, report: dict, curves: dict
) -> None:
    """Reject invalid or inconsistent version-1 payloads before any publication."""
    try:
        _validate(manifest, prediction, report, curves)
    except (
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        ValueError,
        OverflowError,
    ) as error:
        raise ValueError(f"invalid publication: {error}") from error


def _validate(manifest: dict, prediction: dict, report: dict, curves: dict) -> None:
    _require(
        all(isinstance(item, dict) for item in (manifest, prediction, report, curves)),
        "JSON roots must be objects",
    )
    json.dumps([manifest, prediction, report, curves], allow_nan=False)
    _require(
        type(manifest["schema_version"]) is int
        and manifest["schema_version"] == 1
        and is_release_id(manifest["release_id"]),
        "unsupported schema or release ID",
    )
    _require(manifest["files"] == DATA_FILES, "unexpected publication filenames")
    metadata = manifest["model_metadata"]
    start, end = (
        date.fromisoformat(metadata[key]) for key in ("dataset_start", "dataset_end")
    )
    _require(start <= end, "invalid dataset dates")
    for timestamp in (manifest["created_at"], metadata["trained_at"]):
        _require(
            datetime.fromisoformat(timestamp).tzinfo is not None,
            "timestamps need a timezone",
        )
    for key in ("model", "dataset"):
        _require(
            re.fullmatch(r"[0-9a-f]{64}", manifest["source_sha256"][key]) is not None,
            "invalid source hash",
        )
    next_year, next_month = (
        (end.year + 1, 1) if end.month == 12 else (end.year, end.month + 1)
    )
    _require(
        prediction["month"] == f"{next_year:04d}-{next_month:02d}"
        and prediction["prediction"]["signal_date"] == end.isoformat()
        and prediction["prediction"]["target_period"] == prediction["month"],
        "prediction does not follow the dataset cutoff",
    )
    weights = prediction["allocation"]
    _require(
        set(weights) == ASSETS
        and all(
            type(value) in (float, int) and 0 <= value <= 1
            for value in weights.values()
        )
        and math.isclose(sum(weights.values()), 1),
        "invalid allocation weights",
    )
    rows = report["results"]
    if "execution" in report:
        _require(
            report["execution"] == "modal_half_step_with_drift",
            "unknown execution rule",
        )
    _require(
        len(rows) == len(STRATEGIES)
        and {row["strategy"] for row in rows} == STRATEGIES,
        "unexpected strategy results",
    )
    _require(
        type(report["risk_free_rate"]) in (float, int)
        and report["risk_free_rate"] == 0
        and type(report["holdout_months"]) is int
        and report["holdout_months"] > 0,
        "invalid evaluation settings",
    )
    dates = curves["dates"]
    parsed = [date.fromisoformat(value) for value in dates]
    _require(
        len(dates) == report["holdout_months"] + 1
        and dates == sorted(set(dates))
        and len(dates) >= 2,
        "invalid curve dates",
    )
    _require(
        dates[0] == report["training_end"]
        and dates[1] == report["holdout_start"]
        and dates[-1] == report["holdout_end"],
        "curves do not cover the reported period",
    )
    _require(
        start <= date.fromisoformat(report["training_start"]) <= parsed[0]
        and parsed[-1] <= end,
        "evaluation is outside source history",
    )
    _require(
        all(
            value.day == calendar.monthrange(value.year, value.month)[1]
            for value in parsed
        )
        and all(
            right.year * 12 + right.month == left.year * 12 + left.month + 1
            for left, right in zip(parsed, parsed[1:])
        ),
        "curves must contain consecutive month-ends",
    )
    _require(set(curves["series"]) == STRATEGIES, "unexpected curve strategies")
    for row in rows:
        _require(
            all(
                type(row[key]) in (float, int)
                for key in (*METRICS, "final_value", "total_return")
            ),
            "metrics must be numbers",
        )
        values = curves["series"][row["strategy"]]
        _require(
            len(values) == len(dates)
            and all(type(value) in (float, int) and value > 0 for value in values)
            and values[0] == 1,
            "invalid equity curve",
        )
        _require(
            math.isclose(values[-1], row["final_value"])
            and math.isclose(values[-1] - 1, row["total_return"], abs_tol=1e-8),
            "curve values do not match reported returns",
        )
    results = {row["strategy"]: row for row in rows}
    differences = report["model_minus_baselines"]
    _require(
        len(differences) == len(STRATEGIES) - 1
        and {row["baseline"] for row in differences} == STRATEGIES - {"model_b"},
        "unexpected baseline comparisons",
    )
    for row in differences:
        for key in (*METRICS, "total_return"):
            _require(
                math.isclose(
                    row[f"model_minus_{key}"],
                    results["model_b"][key] - results[row["baseline"]][key],
                    abs_tol=1e-8,
                ),
                "baseline differences do not match metrics",
            )


def read_publication(package: Path) -> dict[str, dict]:
    """Read the four allowed JSON files and validate their shared contract."""
    payloads = {
        name: json.loads((package / name).read_text(encoding="utf-8")) for name in FILES
    }
    validate_publication(*(payloads[name] for name in FILES))
    return payloads
