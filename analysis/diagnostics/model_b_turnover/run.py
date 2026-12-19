"""Compare fixed turnover rules and audit the Model B market simulator."""

# ruff: noqa: E402 -- standalone runner adds the repository's src directory

import argparse
import json
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_DIR.parents[2] / "src"))

from agents.q_learning import QLearningAgent
from agents.training import QLearningTrainingConfig
from experiments.model_b import validation_windows
from experiments.model_b_turnover import RULES, audit_simulator, evaluate_turnover
from prediction.next_allocation import train_allocation_model
from simulation.market_simulator import MarketSimulator, SimulationConfig

VALIDATION_SEEDS = (123, 456, 789)
SIMULATOR_SEED = 2027
REPLAY_METRICS = ("total_return", "sharpe", "average_turnover")


def run(source: Path, output: Path, episodes: int, audit_episodes: int) -> None:
    """Run a paired comparison using the completed search's data and checkpoints."""
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    if min(episodes, audit_episodes) < 1:
        raise ValueError("episode counts must be positive")
    output.parent.mkdir(parents=True, exist_ok=True)
    protocol_bytes = (source / "protocol.json").read_bytes()
    protocol = json.loads(protocol_bytes)
    selection = json.loads((source / "selection.json").read_text())
    if (
        protocol["pilot"]
        or sha256(protocol_bytes).hexdigest() != selection["protocol_sha256"]
    ):
        raise ValueError(
            "source must be a completed non-pilot search with matching protocol"
        )
    dataset_path = Path(protocol["dataset"])
    if sha256(dataset_path.read_bytes()).hexdigest() != protocol["dataset_sha256"]:
        raise ValueError("dataset differs from the source search")
    dataset = pd.read_parquet(dataset_path)
    config = QLearningTrainingConfig(**selection["training_config"])
    simulation = SimulationConfig(**protocol["simulation"])
    settings = protocol["settings"]
    windows, development, test = validation_windows(
        dataset,
        settings["train_months"],
        settings["validation_months"],
        settings["test_months"],
    )
    if set(VALIDATION_SEEDS) & set(settings["seeds"]):
        raise ValueError("validation seeds must differ from those in the source run")
    previous = pd.read_csv(source / "test.csv").query("strategy == 'modal'")
    replay_train = development.iloc[
        -(settings["train_months"] + settings["validation_months"]) :
    ]
    metrics, paths, audit, details = [], [], [], []
    checkpoint_hashes = {}
    for model in ("reference", "selected"):
        for seed in settings["seeds"]:
            print(f"Historical replay: {model}, seed {seed}", flush=True)
            checkpoint = source / "models" / f"{model}_{seed}.json"
            checkpoint_hashes[checkpoint.name] = sha256(
                checkpoint.read_bytes()
            ).hexdigest()
            agent = QLearningAgent.load(checkpoint)
            report, path = evaluate_turnover(agent, replay_train, test)
            expected = previous.query("model == @model and seed == @seed").iloc[0]
            for metric in REPLAY_METRICS:
                actual = report.loc[report.strategy == "monthly", metric].item()
                if abs(actual - expected[metric]) > 1e-10:
                    raise ValueError(
                        f"original policy replay differs: {model}/{seed}/{metric}"
                    )
            labels = dict(phase="historical_replay", model=model, window=0, seed=seed)
            metrics.append(report.assign(**labels))
            paths.append(path.reset_index().assign(**labels))
    for window, (train, validation) in enumerate(windows):
        print(f"Simulator audit: validation window {window}", flush=True)
        simulator = MarketSimulator.fit(
            train, replace(simulation, seed=SIMULATOR_SEED + window)
        )
        signal, by_level = audit_simulator(train, validation, simulator, audit_episodes)
        dates = dict(
            window=window,
            start=validation.index[0].date(),
            end=validation.index[-1].date(),
        )
        audit.append(signal.assign(**dates))
        details.append(by_level.assign(**dates))
        for seed in VALIDATION_SEEDS:
            print(
                f"Validation window {window}, seed {seed}, {episodes} episodes",
                flush=True,
            )
            trained = train_allocation_model(
                train,
                replace(config, episodes=episodes, seed=seed),
                simulation_config=replace(simulation, seed=seed),
            )
            report, path = evaluate_turnover(trained.agent, train, validation)
            labels = dict(
                phase="validation", model="selected_short", window=window, seed=seed
            )
            metrics.append(report.assign(**labels))
            paths.append(path.reset_index().assign(**labels))

    with TemporaryDirectory(prefix=".turnover-", dir=output.parent) as temporary:
        staging = Path(temporary) / "results"
        staging.mkdir()
        metadata = dict(
            source=str(source.resolve()),
            protocol_sha256=selection["protocol_sha256"],
            dataset_sha256=protocol["dataset_sha256"],
            checkpoint_sha256=checkpoint_hashes,
            rules=RULES,
            validation_episodes=episodes,
            validation_seeds=VALIDATION_SEEDS,
            audit_episodes=audit_episodes,
            audit_seed_start=SIMULATOR_SEED,
        )
        (staging / "protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (staging / "README.md").write_text(
            "# Model B turnover experiment results\n\n"
            "See the parent README for accounting, methods and interpretation.\n\n"
            "`metrics.csv` and `paths.csv` contain all paired replays. "
            "`signal.csv` summarizes the feature audit; `signal_by_level.csv` "
            "contains group counts and asset means. `protocol.json` records inputs.\n"
        )
        for name, frames in (
            ("metrics", metrics),
            ("paths", paths),
            ("signal", audit),
            ("signal_by_level", details),
        ):
            pd.concat(frames, ignore_index=True).to_csv(
                staging / f"{name}.csv", index=False
            )
        staging.rename(output)
    print(output, flush=True)


def main() -> None:
    """Parse experiment settings and run the local diagnostic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Completed corrected HPO run")
    parser.add_argument("--output", type=Path, default=RUN_DIR / "results")
    parser.add_argument("--episodes", type=int, default=500, help="Per validation fit")
    parser.add_argument(
        "--audit-episodes", type=int, default=100, help="Per audit window"
    )
    args = parser.parse_args()
    run(args.source, args.output, args.episodes, args.audit_episodes)


if __name__ == "__main__":
    main()
