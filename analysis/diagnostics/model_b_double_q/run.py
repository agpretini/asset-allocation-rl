"""Compare the two tabular update rules on paired historical validation windows."""

# ruff: noqa: E402 -- standalone runner adds the repository's src directory

import argparse
import json
import sys
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_DIR.parents[2] / "src"))

from backtesting.drift import REBALANCE_COST, drift_baselines, replay_with_drift
from backtesting.modal import modal_targets
from config.models import load_model_config
from env.action_space import generate_action_space
from experiments.model_b import diagnostic_metrics, validation_windows
from prediction.next_allocation import train_allocation_model
from simulation.market_simulator import ASSET_KEYS, RETURN_COLUMNS, SimulationConfig

SEEDS = (123, 456, 789)


def select_fixed_target(train: pd.DataFrame) -> list[float]:
    """Choose a monthly constant target by compounded net training return."""
    actions = np.asarray(generate_action_space())
    growth = 1 + train.loc[:, list(RETURN_COLUMNS)].to_numpy()
    gross = growth @ actions.T
    drifted = growth[:, None, :] * actions / gross[:, :, None]
    pre_trade = np.concatenate([np.full((1, len(actions), 4), 0.25), drifted[:-1]])
    turnover = 0.5 * np.abs(actions - pre_trade).sum(axis=2)
    wealth = ((1 - REBALANCE_COST * turnover) * gross).prod(axis=0)
    return actions[wealth.argmax()].tolist()


def run(source: Path, output: Path, episodes: int) -> None:
    """Train both rules on identical market episodes and write the paired results."""
    if output.exists() or episodes < 1:
        raise ValueError("output must be new and episodes must be positive")
    protocol_path = source / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    selection = json.loads((source / "selection.json").read_text())
    if (
        protocol["pilot"]
        or sha256(protocol_path.read_bytes()).hexdigest()
        != selection["protocol_sha256"]
    ):
        raise ValueError("source must be a completed full search")
    dataset_path = Path(protocol["dataset"])
    if sha256(dataset_path.read_bytes()).hexdigest() != protocol["dataset_sha256"]:
        raise ValueError("dataset does not match the source search")
    settings = protocol["settings"]
    windows, _, _ = validation_windows(
        pd.read_parquet(dataset_path),
        settings["train_months"],
        settings["validation_months"],
        settings["test_months"],
    )
    double, feature_mode = load_model_config("double_q_model_b")
    single = replace(double, algorithm="q_learning")
    if asdict(single) != {"algorithm": "q_learning", **selection["training_config"]}:
        raise ValueError("comparison configuration differs from the source winner")
    simulation = SimulationConfig(**protocol["simulation"])
    reports, traces = [], []

    def record(
        name: str, path: pd.DataFrame, window: int, seed: int | None = None
    ) -> None:
        labels = dict(strategy=name, window=window, seed=seed)
        reports.append({**labels, **diagnostic_metrics(path)})
        traces.append(path.reset_index(names="date").assign(**labels))

    for window, (train, validation) in enumerate(windows):
        fixed = select_fixed_target(train)
        targets = pd.DataFrame(
            [fixed] * len(validation), index=validation.index, columns=list(ASSET_KEYS)
        )
        record("fixed_train", replay_with_drift(targets, validation), window)
        for name, path in drift_baselines(train, validation).items():
            record(name, path, window)
        for seed in SEEDS:
            for config in (single, double):
                print(
                    f"Window {window + 1}, seed {seed}, {config.algorithm}", flush=True
                )
                result = train_allocation_model(
                    train,
                    replace(config, seed=seed, episodes=episodes),
                    feature_mode,
                    replace(simulation, seed=seed),
                )
                targets = modal_targets(result.agent, train, validation)
                path = replay_with_drift(targets, validation, step=0.5)
                record(config.algorithm, path, window, seed)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".double-q-", dir=output.parent) as temporary:
        staging = Path(temporary) / "results"
        staging.mkdir()
        metadata = dict(
            source=str(source.resolve()),
            protocol_sha256=selection["protocol_sha256"],
            dataset_sha256=protocol["dataset_sha256"],
            training_configs=[
                asdict(replace(config, episodes=episodes))
                for config in (single, double)
            ],
            simulation=asdict(replace(simulation, episode_count=episodes)),
            seeds=SEEDS,
            feature_mode=feature_mode,
            step=0.5,
            rebalance_cost=REBALANCE_COST,
            windows=[
                dict(
                    train_start=str(t.index[0].date()),
                    train_end=str(t.index[-1].date()),
                    validation_start=str(v.index[0].date()),
                    validation_end=str(v.index[-1].date()),
                )
                for t, v in windows
            ],
        )
        (staging / "protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (staging / "README.md").write_text(
            "# Double Q comparison outputs\n\n"
            "`metrics.csv` stores metrics by window and seed. `paths.csv` records "
            "the positions and returns. `protocol.json` records the input hashes "
            "and settings. See the parent README for the experimental protocol.\n"
        )
        pd.DataFrame(reports).to_csv(staging / "metrics.csv", index=False)
        pd.concat(traces, ignore_index=True).to_csv(staging / "paths.csv", index=False)
        staging.rename(output)
    print(output, flush=True)


def main() -> None:
    """Run a small research comparison from an existing full search."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=RUN_DIR / "results")
    parser.add_argument("--episodes", type=int, default=500)
    args = parser.parse_args()
    run(args.source, args.output, args.episodes)


if __name__ == "__main__":
    main()
