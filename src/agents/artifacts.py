"""Read immutable local model snapshots shared by the API and publication CLI."""

import json
from pathlib import Path


def load_current_snapshot(artifacts_root: Path) -> tuple[Path, dict]:
    """Resolve the active snapshot once, keeping its model and metadata together."""
    model_root = artifacts_root / "model"
    pointer = model_root / "current.json"
    if not pointer.exists():
        raise FileNotFoundError("no trained model; call POST /retrain first")
    snapshot = model_root / json.loads(pointer.read_text(encoding="utf-8"))
    metadata = json.loads((snapshot / "metadata.json").read_text(encoding="utf-8"))
    return snapshot, metadata
