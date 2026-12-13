"""The preview serves web assets and JSON, without exposing model artifacts."""

import importlib.util
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "web/serve.py"
SPEC = importlib.util.spec_from_file_location("web_preview", SOURCE)
preview = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preview)


def test_preview_reads_the_pointer_live_without_selecting_newest(
    tmp_path: Path,
) -> None:
    handler = object.__new__(preview.PreviewHandler)
    handler.data_root = tmp_path
    handler.directory = str(preview.WEB_ROOT)
    path = Path(handler.translate_path("/data/current.json"))
    assert path == tmp_path / "current.json"
    assert not path.exists()
    path.write_text('{"release_id":"20260101T120000_aabbccdd"}')
    assert "aabbccdd" in Path(handler.translate_path("/data/current.json")).read_text()
    path.write_text('{"release_id":"20260102T120000_deadbeef"}')
    assert "deadbeef" in Path(handler.translate_path("/data/current.json")).read_text()


def test_preview_does_not_expose_paths_outside_the_package(tmp_path: Path) -> None:
    handler = object.__new__(preview.PreviewHandler)
    handler.data_root = tmp_path
    handler.directory = str(preview.WEB_ROOT)
    assert handler.translate_path(
        "/data/releases/20260101T120000_aabbccdd/manifest.json?version=1"
    ) == str(tmp_path / "releases/20260101T120000_aabbccdd/manifest.json")
    for path in (
        "/data/../model.json",
        "/data/%2e%2e/metadata.json",
        "/data/trained_model.json",
        "/data/releases/.prepare-test/manifest.json",
        "/data/releases/20260101T120000_aabbccdd/trained_model.json",
        "/data/releases/%2e%2e/metadata.json",
    ):
        assert handler.translate_path(path) == str(preview.WEB_ROOT / ".not-found")
    assert (
        Path(handler.translate_path("/../../pyproject.toml")).parent == preview.WEB_ROOT
    )


def test_preview_can_start_without_a_publication(tmp_path: Path) -> None:
    handler = object.__new__(preview.PreviewHandler)
    handler.data_root = tmp_path
    handler.directory = str(preview.WEB_ROOT)
    assert not Path(handler.translate_path("/data/current.json")).exists()
