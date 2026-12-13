"""Preparation, atomic activation and rollback preserve prior good versions."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from config.paths import PROJECT_ROOT
from publication import releases
from publication.export import export_publication
from publication.validation import FILES, read_publication


@pytest.fixture
def package(saved_snapshot: Path) -> Path:
    return export_publication(saved_snapshot)


def files(root: Path) -> dict:
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def second_package(package: Path, tmp_path: Path) -> Path:
    payloads = read_publication(package)
    payloads["manifest.json"]["release_id"] = "20260102T120000_deadbeef"
    destination = tmp_path / "second"
    destination.mkdir()
    for name, payload in payloads.items():
        (destination / name).write_text(json.dumps(payload))
    return destination


def test_prepare_is_idempotent_and_does_not_activate(
    package: Path, tmp_path: Path
) -> None:
    data = tmp_path / "data"
    source = files(package)
    target = releases.prepare_release(package, data)
    assert target.name == package.name
    assert {path.name for path in target.iterdir()} == set(FILES)
    assert not (data / "current.json").exists()
    assert releases.prepare_release(package, data) == target
    assert files(package) == source


def test_activation_and_rollback_do_not_change_versions(
    package: Path, tmp_path: Path
) -> None:
    data = tmp_path / "data"
    first = releases.prepare_release(package, data)
    releases.activate_release(first.name, data)
    before = (data / "current.json").read_bytes()
    second = releases.prepare_release(second_package(package, tmp_path), data)
    assert (data / "current.json").read_bytes() == before
    versions = files(data / "releases")
    releases.activate_release(second.name, data)
    assert json.loads((data / "current.json").read_text())["release_id"] == second.name
    releases.activate_release(first.name, data)
    assert json.loads((data / "current.json").read_text())["release_id"] == first.name
    assert files(data / "releases") == versions


def test_release_id_cannot_be_overwritten(package: Path, tmp_path: Path) -> None:
    data = tmp_path / "data"
    target = releases.prepare_release(package, data)
    before = files(data)
    manifest = json.loads((package / "manifest.json").read_text())
    manifest["created_at"] = "2026-01-02T12:00:00+00:00"
    (package / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="cannot be overwritten"):
        releases.prepare_release(package, data)
    assert files(data) == before
    assert target.exists()


@pytest.mark.parametrize("failure", ["copy", "activate"])
def test_io_failure_preserves_current_and_cleans_temporary_files(
    package: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    data = tmp_path / "data"
    first = releases.prepare_release(package, data)
    releases.activate_release(first.name, data)
    source = second_package(package, tmp_path)
    if failure == "activate":
        target = releases.prepare_release(source, data)
    before = files(data)
    original_write = Path.write_text
    original_replace = Path.replace

    def fail_write(path, *args, **kwargs):
        if path.name == "holdout.json":
            raise OSError("copy failed")
        return original_write(path, *args, **kwargs)

    def fail_replace(path, destination):
        if Path(destination).name == "current.json":
            raise OSError("activation failed")
        return original_replace(path, destination)

    monkeypatch.setattr(Path, "write_text", fail_write)
    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError):
        if failure == "copy":
            releases.prepare_release(source, data)
        else:
            releases.activate_release(target.name, data)
    assert files(data) == before
    assert not list(data.glob(".current-*"))
    assert not list((data / "releases").glob(".prepare-*"))


@pytest.mark.parametrize(
    "failure", ["missing", "id", "nan", "curve", "comparison", "schema"]
)
def test_activation_revalidates_and_preserves_current(
    package: Path,
    tmp_path: Path,
    failure: str,
) -> None:
    data = tmp_path / "data"
    first = releases.prepare_release(package, data)
    releases.activate_release(first.name, data)
    target = releases.prepare_release(second_package(package, tmp_path), data)
    before = (data / "current.json").read_bytes()
    if failure == "missing":
        (target / "prediction.json").unlink()
    else:
        payloads = read_publication(target)
        if failure == "id":
            payloads["manifest.json"]["release_id"] = package.name
        elif failure == "schema":
            payloads["manifest.json"]["schema_version"] = 2
        elif failure == "nan":
            payloads["holdout.json"]["results"][0]["sharpe"] = float("nan")
        elif failure == "curve":
            payloads["equity-curves.json"]["series"]["model_b"][-1] += 1
        else:
            payloads["holdout.json"]["model_minus_baselines"][0][
                "model_minus_sharpe"
            ] += 1
        for name, payload in payloads.items():
            (target / name).write_text(json.dumps(payload))
    with pytest.raises((ValueError, FileNotFoundError)):
        releases.activate_release(target.name, data)
    assert (data / "current.json").read_bytes() == before


@pytest.mark.parametrize(
    "release_id", ["../model", "/tmp/model", "", "https://example.com", None]
)
def test_invalid_release_ids_are_rejected(tmp_path: Path, release_id: str) -> None:
    with pytest.raises(ValueError, match="invalid release ID"):
        releases.activate_release(release_id, tmp_path)
    assert not list(tmp_path.iterdir())


def test_release_cli(package: Path, tmp_path: Path) -> None:
    command = [
        sys.executable,
        "src/publication/releases.py",
        "--data-dir",
        str(tmp_path / "data"),
    ]
    for args in (["prepare", str(package)], ["activate", package.name]):
        subprocess.run(
            [*command, *args], cwd=PROJECT_ROOT, check=True, capture_output=True
        )
    result = subprocess.run(
        [*command, "list"], cwd=PROJECT_ROOT, check=True, capture_output=True, text=True
    )
    assert f"* {package.name}" in result.stdout
