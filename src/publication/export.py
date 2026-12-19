"""Export one coherent, JSON-only publication from the current model snapshot."""

import argparse
import hashlib
import json
import logging
import re
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.artifacts import load_current_snapshot
from agents.q_learning import QLearningAgent
from agents.training import QLearningTrainingConfig
from backtesting.holdout import run_holdout_comparison
from config.paths import PROJECT_ROOT
from prediction.next_allocation import predict_allocations
from publication.validation import validate_publication
from simulation.market_simulator import ASSET_KEYS, SimulationConfig

logger = logging.getLogger(__name__)


def export_publication(
    artifacts_root: Path = PROJECT_ROOT / "artifacts",
    output_root: Path | None = None,
    *,
    snapshot_id: str | None = None,
) -> Path:
    """Reuse saved inference and pre-holdout training; never replace source files."""
    if snapshot_id is None:
        snapshot, metadata = load_current_snapshot(artifacts_root)
    else:
        if not re.fullmatch(r"run_[a-zA-Z0-9_]+", snapshot_id):
            raise ValueError("invalid model snapshot ID")
        snapshot = artifacts_root / "model" / snapshot_id
        metadata = json.loads((snapshot / "metadata.json").read_text(encoding="utf-8"))
    model_path = snapshot / "trained_model.json"
    dataset_path = snapshot / "monthly_dataset.parquet"
    dataset = pd.read_parquet(dataset_path)
    if (
        dataset.index.min().date().isoformat() != metadata["dataset_start"]
        or dataset.index.max().date().isoformat() != metadata["dataset_end"]
    ):
        raise ValueError("saved dataset dates do not match model metadata")
    agent = QLearningAgent.load(model_path)
    agent.set_training(False)
    signal = next(
        prediction
        for prediction in predict_allocations(
            dataset,
            agent,
            feature_mode=metadata["feature_mode"],
        )
        if prediction.method == "model_b_modal_market_policy"
    )
    prediction = {
        "month": signal.target_period,
        "allocation": {asset: getattr(signal, f"w_{asset}") for asset in ASSET_KEYS},
        "prediction": signal.to_dict(),
    }
    logger.info("Computing holdout comparison using saved training parameters")
    holdout = run_holdout_comparison(
        dataset,
        QLearningTrainingConfig(**metadata["training_config"]),
        feature_mode=metadata["feature_mode"],
        simulation_config=SimulationConfig(**metadata["simulation_config"]),
        include_curves=True,
    )
    curves = holdout.pop("equity_curves")
    now = datetime.now(UTC)
    release_id = f"{now:%Y%m%dT%H%M%S}_{uuid4().hex[:8]}"
    manifest = {
        "schema_version": 1,
        "release_id": release_id,
        "created_at": now.isoformat(),
        "model_id": snapshot.name,
        "model_metadata": metadata,
        "source_sha256": {
            "model": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "dataset": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        },
        "files": {
            "prediction": "prediction.json",
            "holdout": "holdout.json",
            "equity_curves": "equity-curves.json",
        },
    }
    payloads = {
        "prediction.json": prediction,
        "holdout.json": holdout,
        "equity-curves.json": curves,
        "manifest.json": manifest,
    }
    validate_publication(manifest, prediction, holdout, curves)
    # Serialize first; reject NaN/Infinity before creating any output directory.
    documents = {
        name: json.dumps(payload, indent=2, allow_nan=False) + "\n"
        for name, payload in payloads.items()
    }
    destination = (output_root or artifacts_root / "publication") / release_id
    destination.mkdir(parents=True)
    try:
        for name, document in documents.items():
            (destination / name).write_text(document, encoding="utf-8")
    except Exception:
        shutil.rmtree(destination)
        raise
    logger.info("Publication exported to %s", destination)
    return destination


def main() -> None:
    """Export locally from repository root, optionally choosing an output root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts-dir", type=Path, default=PROJECT_ROOT / "artifacts"
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--snapshot", help="Export a staged model snapshot by ID")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    export_publication(
        artifacts_root=args.artifacts_dir,
        output_root=args.output_dir,
        snapshot_id=args.snapshot,
    )


if __name__ == "__main__":
    main()
