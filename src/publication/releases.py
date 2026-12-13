"""Prepare immutable data releases and atomically select the active one."""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.paths import PROJECT_ROOT
from publication.validation import FILES, is_release_id, read_publication

DATA_ROOT = PROJECT_ROOT / "web/data"


def prepare_release(source: Path, data_root: Path = DATA_ROOT) -> Path:
    """Validate and copy only public JSON; preparation never changes current.json."""
    payloads = read_publication(source)
    release_id = payloads["manifest.json"]["release_id"]
    documents = {
        name: json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
        for name, value in payloads.items()
    }
    root = data_root / "releases"
    destination = root / release_id
    if destination.exists():
        if any(
            (destination / name).read_text(encoding="utf-8") != text
            for name, text in documents.items()
        ):
            raise ValueError("a release ID cannot be overwritten with different data")
        return destination
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=root) as temporary:
        staging = Path(temporary) / release_id
        staging.mkdir()
        for name, text in documents.items():
            (staging / name).write_text(text, encoding="utf-8")
        staging.rename(destination)
    return destination


def activate_release(release_id: str, data_root: Path = DATA_ROOT) -> Path:
    """Select a validated prepared version; use the same command for rollback."""
    if not is_release_id(release_id):
        raise ValueError("invalid release ID")
    package = data_root / "releases" / release_id
    payloads = read_publication(package)
    if payloads["manifest.json"]["release_id"] != release_id:
        raise ValueError("release directory and manifest ID disagree")
    pointer = {
        "schema_version": 1,
        "release_id": release_id,
        "activated_at": datetime.now(UTC).isoformat(),
    }
    temporary = data_root / f".current-{uuid4().hex}.tmp"
    try:
        temporary.write_text(json.dumps(pointer, indent=2) + "\n", encoding="utf-8")
        temporary.replace(data_root / "current.json")
    finally:
        temporary.unlink(missing_ok=True)
    return package


def main() -> None:
    """Prepare, activate or list local releases without training or networking."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare").add_argument("source", type=Path)
    commands.add_parser("activate").add_argument("release_id")
    commands.add_parser("list")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            print(f"Prepared: {prepare_release(args.source, args.data_dir)}")
        elif args.command == "activate":
            print(f"Activated: {activate_release(args.release_id, args.data_dir).name}")
        else:
            pointer = args.data_dir / "current.json"
            active = (
                json.loads(pointer.read_text())["release_id"]
                if pointer.exists()
                else None
            )
            for path in sorted((args.data_dir / "releases").glob("*/manifest.json")):
                if is_release_id(path.parent.name) and all(
                    (path.parent / name).is_file() for name in FILES
                ):
                    marker = "*" if path.parent.name == active else " "
                    print(f"{marker} {path.parent.name}")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
