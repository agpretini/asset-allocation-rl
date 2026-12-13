"""Vercel output excludes private data and rejects inconsistent releases."""

import json
import re
from pathlib import Path

import pytest

from config.paths import PROJECT_ROOT
from publication.build_vercel import WEB_FILES, build_vercel
from publication.export import export_publication
from publication.releases import activate_release, prepare_release
from publication.validation import FILES, read_publication


@pytest.fixture
def data(saved_snapshot: Path, tmp_path: Path) -> Path:
    root = tmp_path / "data"
    release = prepare_release(export_publication(saved_snapshot), root)
    activate_release(release.name, root)
    return root


def files(root: Path) -> dict:
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_build_only_public_files_and_preserve_prior_releases(
    data: Path, tmp_path: Path
) -> None:
    first = json.loads((data / "current.json").read_text())["release_id"]
    payloads = read_publication(data / "releases" / first)
    second = "20260102T120000_deadbeef"
    payloads["manifest.json"]["release_id"] = second
    source = tmp_path / "second"
    source.mkdir()
    for name, payload in payloads.items():
        (source / name).write_text(json.dumps(payload))
    prepare_release(source, data)
    activate_release(second, data)
    (data / "releases" / first / "trained_model.json").write_text("PRIVATE")
    (data / "secret.txt").write_text("PRIVATE")
    output = tmp_path / "output"
    output.mkdir()
    (output / "stale.txt").write_text("stale")
    pointer = (data / "current.json").read_bytes()
    assert build_vercel(data, output) == output
    expected = {"config.json", "static/data/current.json"}
    expected.update(f"static/{name}" for name in WEB_FILES)
    expected.update(
        f"static/data/releases/{release_id}/{name}"
        for release_id in (first, second)
        for name in FILES
    )
    assert {str(path) for path in files(output)} == expected
    assert (data / "current.json").read_bytes() == pointer
    for release_id in (first, second):
        read_publication(output / "static/data/releases" / release_id)
    before = files(output)
    build_vercel(data, output)
    assert files(output) == before


@pytest.mark.parametrize("failure", ["pointer", "missing", "curve", "id"])
def test_invalid_data_preserves_previous_build(
    data: Path, tmp_path: Path, failure: str
) -> None:
    output = build_vercel(data, tmp_path / "output")
    before = files(output)
    active = json.loads((data / "current.json").read_text())["release_id"]
    release = data / "releases" / active
    if failure == "pointer":
        (data / "current.json").write_text(
            '{"schema_version":1,"release_id":"../model"}'
        )
    elif failure == "missing":
        (release / "prediction.json").unlink()
    elif failure == "curve":
        path = release / "equity-curves.json"
        curves = json.loads(path.read_text())
        curves["series"]["model_b"][-1] += 1
        path.write_text(json.dumps(curves))
    else:
        path = release / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["release_id"] = "20260102T120000_deadbeef"
        path.write_text(json.dumps(manifest))
    with pytest.raises((ValueError, OSError)):
        build_vercel(data, output)
    assert files(output) == before


def test_cache_policy_and_git_opt_out() -> None:
    config = json.loads((PROJECT_ROOT / "web/vercel-output.json").read_text())
    assert config["version"] == 3

    def cache_for(path: str, exists: bool = True) -> str:
        headers = {}
        for route in config["routes"]:
            if route.get("handle") == "filesystem":
                if exists:
                    break
            elif re.fullmatch(route["src"], path):
                headers.update(route.get("headers", {}))
                if not route.get("continue"):
                    break
        return headers["Cache-Control"]

    version = "/data/releases/20260102T120000_deadbeef/prediction.json"
    assert cache_for("/data/current.json") == "no-store"
    assert cache_for(version) == "public, max-age=31536000, immutable"
    assert cache_for(version, exists=False) == "no-store"
    assert "must-revalidate" in cache_for("/app.js")
    assert cache_for("/trained_model.json", exists=False) == "no-store"
    project = json.loads((PROJECT_ROOT / "vercel.json").read_text())
    assert project["git"]["deploymentEnabled"] is False
