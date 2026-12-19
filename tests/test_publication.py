"""Publication matches existing results and preserves saved production artifacts."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from api import service
from backtesting import holdout
from config.paths import PROJECT_ROOT
from publication import export


def _files(root: Path) -> dict[Path, bytes]:
    """Capture files for immutability checks."""
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_export_contract_matches_api_and_keeps_source_unchanged(
    saved_snapshot: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(service, "ARTIFACTS_ROOT", saved_snapshot)
    monkeypatch.setattr(service, "PROJECT_ROOT", saved_snapshot.parent)
    expected_prediction = service.predict("2026-01")
    expected_holdout = service.analysis()
    sources = _files(saved_snapshot)
    train = holdout.train_allocation_model
    training_dates = []

    def record_training(dataset, *args):
        training_dates.append((dataset.index.min(), dataset.index.max()))
        return train(dataset, *args)

    monkeypatch.setattr(holdout, "train_allocation_model", record_training)
    output = export.export_publication(saved_snapshot)
    payloads = {path.name: json.loads(path.read_text()) for path in output.iterdir()}
    assert set(payloads) == {
        "manifest.json",
        "prediction.json",
        "holdout.json",
        "equity-curves.json",
    }
    assert {path: path.read_bytes() for path in sources} == sources
    assert training_dates == [(pd.Timestamp("2019-01-31"), pd.Timestamp("2023-12-31"))]
    assert (
        payloads["prediction.json"]["allocation"] == expected_prediction["allocation"]
    )
    assert (
        payloads["prediction.json"]["prediction"] == expected_prediction["prediction"]
    )
    assert payloads["holdout.json"]["results"] == expected_holdout["results"]
    assert (
        payloads["holdout.json"]["model_minus_baselines"]
        == expected_holdout["model_minus_baselines"]
    )
    manifest = payloads["manifest.json"]
    assert manifest["schema_version"] == 1
    assert manifest["release_id"] == output.name
    assert manifest["model_id"] == "run_test"
    assert set(manifest["files"].values()) == set(payloads) - {"manifest.json"}
    assert (
        manifest["source_sha256"]["model"]
        == hashlib.sha256(
            (saved_snapshot / "model/run_test/trained_model.json").read_bytes(),
        ).hexdigest()
    )
    assert (
        manifest["source_sha256"]["dataset"]
        == hashlib.sha256(
            (saved_snapshot / "model/run_test/monthly_dataset.parquet").read_bytes(),
        ).hexdigest()
    )
    assert str(saved_snapshot.parent) not in json.dumps(payloads)
    curves = payloads["equity-curves.json"]
    assert len(curves["dates"]) == 25
    assert curves["dates"][0] == "2023-12-31"
    assert curves["dates"][1] == "2024-01-31"
    assert curves["dates"][-1] == "2025-12-31"
    for row in payloads["holdout.json"]["results"]:
        values = curves["series"][row["strategy"]]
        assert len(values) == 25
        assert values[0] == 1.0
        assert values[-1] - 1 == pytest.approx(row["total_return"])


@pytest.mark.parametrize("failure", ["training", "write", "nonfinite", "curve"])
def test_failed_exports_preserve_previous_package_and_source(
    saved_snapshot: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    previous = export.export_publication(saved_snapshot)
    original_files = _files(saved_snapshot)
    compare = export.run_holdout_comparison

    def broken_comparison(*args, **kwargs):
        if failure == "training":
            raise ValueError("training failure")
        report = compare(*args, **kwargs)
        if failure == "curve":
            report["equity_curves"]["series"]["model_b"][-1] += 0.1
        else:
            report["results"][0]["sharpe"] = float("nan")
        return report

    if failure == "write":
        write = Path.write_text

        def fail_write(path, *args, **kwargs):
            if path.name == "holdout.json":
                raise OSError("disk failure")
            return write(path, *args, **kwargs)

        monkeypatch.setattr(Path, "write_text", fail_write)
    else:
        monkeypatch.setattr(export, "run_holdout_comparison", broken_comparison)
    with pytest.raises((ValueError, OSError)):
        export.export_publication(saved_snapshot)
    assert _files(saved_snapshot) == original_files
    assert list(previous.parent.iterdir()) == [previous]


def test_missing_model_creates_no_output(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="retrain"):
        export.export_publication(tmp_path)
    assert not list(tmp_path.iterdir())


def test_export_cli_writes_a_package(saved_snapshot: Path, tmp_path: Path) -> None:
    output_root = tmp_path / "custom_output"
    result = subprocess.run(
        [
            sys.executable,
            "src/publication/export.py",
            "--artifacts-dir",
            str(saved_snapshot),
            "--output-dir",
            str(output_root),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    (package,) = output_root.iterdir()
    assert (package / "manifest.json").exists()
    assert "Publication exported to" in result.stderr


def test_export_can_read_a_staged_double_q_snapshot_without_activation(
    saved_snapshot: Path,
) -> None:
    current = saved_snapshot / "model/current.json"
    pointer = current.read_bytes()
    old = saved_snapshot / "model" / json.loads(pointer)
    staged = old.with_name("run_staged_double_q")
    staged.mkdir()
    for name in ("trained_model.json", "monthly_dataset.parquet"):
        (staged / name).write_bytes((old / name).read_bytes())
    metadata = json.loads((old / "metadata.json").read_text())
    metadata["training_config"]["algorithm"] = "double_q_learning"
    (staged / "metadata.json").write_text(json.dumps(metadata))
    package = export.export_publication(saved_snapshot, snapshot_id=staged.name)
    manifest = json.loads((package / "manifest.json").read_text())
    report = json.loads((package / "holdout.json").read_text())
    assert manifest["model_id"] == staged.name
    assert report["execution"] == "modal_half_step_with_drift"
    assert current.read_bytes() == pointer
