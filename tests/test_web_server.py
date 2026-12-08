"""The preview serves web assets and JSON, without exposing model artifacts."""

import importlib.util
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "web/serve.py"
SPEC = importlib.util.spec_from_file_location("web_preview", SOURCE)
preview = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preview)


def test_preview_selects_newest_complete_package(tmp_path: Path) -> None:
    for name in ("20260101", "20260201", "20260301_incomplete"):
        folder = tmp_path / name
        folder.mkdir()
        for filename in (
            preview.FILES if "incomplete" not in name else {"manifest.json"}
        ):
            (folder / filename).write_text("{}")
    assert preview.find_publication(tmp_path).name == "20260201"
    assert preview.find_publication(tmp_path, tmp_path / "20260101").name == "20260101"
    with pytest.raises(ValueError, match="all four"):
        preview.find_publication(tmp_path, tmp_path / "20260301_incomplete")


def test_preview_does_not_expose_paths_outside_the_package(tmp_path: Path) -> None:
    handler = object.__new__(preview.PreviewHandler)
    handler.publication = tmp_path
    handler.directory = str(preview.WEB_ROOT)
    assert handler.translate_path("/data/manifest.json?version=1") == str(
        tmp_path / "manifest.json"
    )
    for path in (
        "/data/../model.json",
        "/data/%2e%2e/metadata.json",
        "/data/trained_model.json",
    ):
        assert handler.translate_path(path) == str(preview.WEB_ROOT / ".not-found")
    assert (
        Path(handler.translate_path("/../../pyproject.toml")).parent == preview.WEB_ROOT
    )


def test_preview_can_start_without_a_publication(tmp_path: Path) -> None:
    assert preview.find_publication(tmp_path) is None
