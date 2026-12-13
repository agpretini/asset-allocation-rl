"""Build local static Vercel output; never upload files or run model code."""

import argparse
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.paths import PROJECT_ROOT
from publication.validation import is_release_id, read_publication

WEB_ROOT = PROJECT_ROOT / "web"
OUTPUT = PROJECT_ROOT / ".vercel/output"
WEB_FILES = (
    "index.html",
    "styles.css",
    "app.js",
    "chart.js",
    "publication.mjs",
    "assets/arg.svg",
    "assets/ced.svg",
    "assets/sp500.svg",
    "assets/gold.svg",
)


def build_vercel(data_root: Path, output: Path = OUTPUT) -> Path:
    """Snapshot the active pointer and validated releases into a public allowlist."""
    pointer = json.loads((data_root / "current.json").read_text(encoding="utf-8"))
    if not isinstance(pointer, dict):
        raise ValueError("invalid active release pointer")
    active = pointer.get("release_id")
    if pointer.get("schema_version") != 1 or not is_release_id(active):
        raise ValueError("invalid active release pointer")
    packages = {}
    for folder in sorted((data_root / "releases").iterdir()):
        if not is_release_id(folder.name):
            continue
        payloads = read_publication(folder)
        if payloads["manifest.json"]["release_id"] != folder.name:
            raise ValueError("release directory and manifest ID disagree")
        packages[folder.name] = payloads
    if active not in packages:
        raise ValueError("active release is not prepared")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".build-", dir=output.parent) as temporary:
        staging = Path(temporary) / "output"
        static = staging / "static"
        static.mkdir(parents=True)
        for name in WEB_FILES:
            destination = static / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(WEB_ROOT / name, destination)
        shutil.copyfile(WEB_ROOT / "vercel-output.json", staging / "config.json")
        documents = {"data/current.json": pointer}
        for release_id, payloads in packages.items():
            for name, payload in payloads.items():
                documents[f"data/releases/{release_id}/{name}"] = payload
        for name, payload in documents.items():
            destination = static / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(
                json.dumps(payload, allow_nan=False, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        previous = Path(temporary) / "previous"
        if output.exists():
            output.rename(previous)
        try:
            staging.rename(output)
        except OSError:
            if previous.exists():
                previous.rename(output)
            raise
    return output


def main() -> None:
    """Prepare the local artifact without a Vercel account, CLI or network."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=WEB_ROOT / "data")
    args = parser.parse_args()
    try:
        output = build_vercel(args.data_dir)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    size = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    print(f"Prepared locally: {output} ({size:,} bytes). Nothing deployed.")


if __name__ == "__main__":
    main()
