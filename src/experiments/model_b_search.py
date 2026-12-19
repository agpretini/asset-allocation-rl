"""Local research CLI: search on validation, then evaluate a frozen selection."""

import argparse
import hashlib
import json
import logging
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pandas as pd
import yaml

from agents.artifacts import load_current_snapshot
from agents.training import QLearningTrainingConfig
from config.models import load_model_config
from config.paths import HPO_ROOT, PROJECT_ROOT
from experiments.model_b import (
    build_candidates,
    rank_candidates,
    train_and_diagnose,
    validation_windows,
)
from simulation.market_simulator import SimulationConfig, load_simulation_config

logger = logging.getLogger(__name__)


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _load_dataset(protocol: dict) -> pd.DataFrame:
    path = Path(protocol["dataset"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != protocol["dataset_sha256"]:
        raise ValueError("dataset changed; start a new experiment")
    return pd.read_parquet(path)


def search(args: argparse.Namespace) -> Path | None:
    """Checkpoint full seed/window evaluations; never evaluate reserved test returns."""
    settings = yaml.safe_load(args.config.read_text())
    base, feature_mode = load_model_config(settings["base_model"])
    if feature_mode != "compact_regime":
        raise ValueError("this runner supports only Model B compact_regime")
    if args.dataset is None:
        snapshot, metadata = load_current_snapshot(PROJECT_ROOT / "artifacts")
        dataset_path = snapshot / "monthly_dataset.parquet"
        simulation = SimulationConfig(**metadata["simulation_config"])
    else:
        dataset_path = args.dataset.resolve()
        simulation = load_simulation_config()
    if args.pilot:
        settings["seeds"] = [7, 42]
        settings["search_space"] = {
            "episodes": [2, 4],
            "learning_rate": [0.05],
            "epsilon_decay": [0.95],
        }
        base = replace(base, episodes=4)
    seeds = settings["seeds"]
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        raise ValueError("use at least two distinct seeds")
    if settings["selection_policy"] not in {"execution", "modal"}:
        raise ValueError("selection_policy must be execution or modal")
    if settings["benchmark"] not in {
        "sp500",
        "sp500_gold_50_50",
        "equal_weight",
        "momentum",
        "inverse_volatility",
    }:
        raise ValueError("unknown benchmark")
    dataset = pd.read_parquet(dataset_path)
    windows, development, test = validation_windows(
        dataset,
        settings["train_months"],
        settings["validation_months"],
        settings["test_months"],
    )
    candidates = build_candidates(base, settings["search_space"])
    fits = len(candidates) * len(seeds) * len(windows)
    logger.info(
        "%s candidates × %s seeds × %s windows = %s validation fits; "
        "test=%s..%s excluded",
        len(candidates),
        len(seeds),
        len(windows),
        fits,
        test.index[0].date(),
        test.index[-1].date(),
    )
    if args.dry_run:
        return None
    protocol = json.loads(
        json.dumps(
            {
                "schema_version": 1,
                "pilot": args.pilot,
                "settings": settings,
                "base_config": asdict(base),
                "simulation": asdict(simulation),
                "dataset": str(dataset_path.resolve()),
                "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
                "development_end": str(development.index[-1].date()),
                "test_start": str(test.index[0].date()),
                "test_end": str(test.index[-1].date()),
                "objective": (
                    "mean validation excess Sharpe minus population std "
                    "across windows/seeds"
                ),
                "warning": (
                    "Previously inspected historical test; not an untouched "
                    "holdout. No automatic promotion."
                ),
            }
        )
    )
    output = (
        args.output_dir
        or HPO_ROOT
        / f"model_b_corrected_{datetime.now(UTC):%Y%m%dT%H%M%S}_{uuid4().hex[:8]}"
    )
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "protocol.json"
    if config_path.exists():
        saved = json.loads(config_path.read_text())
        saved["base_config"].setdefault("algorithm", "q_learning")
        if saved != protocol:
            raise ValueError(
                "resume protocol differs; use original settings/data or a new directory"
            )
    elif any(output.iterdir()):
        raise ValueError("new experiment output must be empty")
    else:
        _write_json(config_path, protocol)
    (output / "README.md").write_text(
        "# Model B corrected research run\n\n"
        f"Pilot: {args.pilot}. {protocol['warning']}\n\n"
        "`protocol.json` freezes data/settings. `validation.csv` includes all "
        "candidates/windows/seeds. `ranking.csv` uses validation only. "
        "`selection.json` freezes the winner.\n\n"
        "Only evaluate creates `test.csv`, `models/` (per-seed Q-tables) "
        "and `paths/` (monthly actions, costs and capital). "
        "Both child directories have their own README.\n\n"
        "See experiments/mode_comparison/README.md for commands/limitations.\n"
    )
    result_path = output / "validation.csv"
    results = pd.read_csv(result_path) if result_path.exists() else pd.DataFrame()
    completed = set(
        zip(
            results.get("candidate", []),
            results.get("window", []),
            results.get("seed", []),
        )
    )
    for candidate, config in enumerate(candidates):
        for window, (train, validation) in enumerate(windows):
            for seed in seeds:
                if (candidate, window, seed) in completed:
                    continue
                logger.info(
                    "candidate=%s window=%s seed=%s episodes=%s",
                    candidate,
                    window,
                    seed,
                    config.episodes,
                )
                report, _, _ = train_and_diagnose(
                    train, validation, replace(config, seed=seed), simulation
                )
                report = report.assign(
                    candidate=candidate,
                    window=window,
                    seed=seed,
                    phase="validation",
                    train_start=str(train.index[0].date()),
                    train_end=str(train.index[-1].date()),
                    evaluation_start=str(validation.index[0].date()),
                    evaluation_end=str(validation.index[-1].date()),
                )
                results = pd.concat([results, report], ignore_index=True)
                _write_csv(result_path, results)
    ranking = rank_candidates(
        results, settings["benchmark"], settings["selection_policy"]
    )
    if (
        len(ranking) != len(candidates)
        or not (ranking["observations"] == len(seeds) * len(windows)).all()
    ):
        raise ValueError("incomplete validation grid")
    _write_csv(output / "ranking.csv", ranking)
    winner = int(ranking.iloc[0]["candidate"])
    _write_json(
        output / "selection.json",
        {
            "candidate": winner,
            "training_config": asdict(candidates[winner]),
            "score": float(ranking.iloc[0]["score"]),
            "protocol_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        },
    )
    logger.info("Frozen selection saved in %s. Reserved test not evaluated.", output)
    return output


def evaluate(output: Path) -> None:
    """Evaluate only the frozen winner and fixed reference; never rank on test."""
    protocol_path = output / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    selection = json.loads((output / "selection.json").read_text())
    if (
        selection["protocol_sha256"]
        != hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    ):
        raise ValueError("protocol changed after selection")
    if (output / "test.csv").exists():
        raise ValueError("test already evaluated; inspect the existing report")
    dataset = _load_dataset(protocol)
    settings = protocol["settings"]
    _, development, test = validation_windows(
        dataset,
        settings["train_months"],
        settings["validation_months"],
        settings["test_months"],
    )
    train = development.iloc[
        -(settings["train_months"] + settings["validation_months"]) :
    ]
    simulation = SimulationConfig(**protocol["simulation"])
    rows = []
    for directory in ("models", "paths"):
        (output / directory).mkdir(exist_ok=True)
        (output / directory / "README.md").write_text(
            f"# Research {directory}\n\nGenerated final-test artifacts by model/seed. "
            "Not production inputs; see ../README.md and ../protocol.json.\n"
        )
    for label, config in (
        ("selected", selection["training_config"]),
        ("reference", protocol["base_config"]),
    ):
        for seed in settings["seeds"]:
            logger.info("Final historical test: %s seed=%s", label, seed)
            report, paths, agent = train_and_diagnose(
                train,
                test,
                QLearningTrainingConfig(**{**config, "seed": seed}),
                simulation,
            )
            agent.save(output / "models" / f"{label}_{seed}.json")
            for strategy, path in paths.items():
                path.to_csv(output / "paths" / f"{label}_{seed}_{strategy}.csv")
            rows.append(
                report.assign(
                    model=label,
                    seed=seed,
                    phase="test",
                    train_end=str(train.index[-1].date()),
                    evaluation_start=str(test.index[0].date()),
                    evaluation_end=str(test.index[-1].date()),
                )
            )
    results = pd.concat(rows, ignore_index=True)
    _write_csv(output / "test.csv", results)
    means = results.groupby(["model", "strategy"])[
        ["total_return", "gross_total_return", "sharpe", "average_turnover"]
    ].mean()
    lines = [
        "# Model B historical diagnostics",
        "",
        f"Pilot: {protocol['pilot']}. {protocol['warning']}",
        "Pilot reference is shortened; this is not the production model."
        if protocol["pilot"]
        else "Reference uses the fixed operational configuration.",
        "Per-seed metric averages, not independent market samples or a pooled curve.",
        "",
        "| Model | Policy/reference | Net return | Gross return | Sharpe | Turnover |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for (model, strategy), row in means.iterrows():
        lines.append(
            f"| {model} | {strategy} | {row.total_return:.2%} | "
            f"{row.gross_total_return:.2%} | {row.sharpe:.3f} | "
            f"{row.average_turnover:.2%} |"
        )
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    logger.info(
        "Test diagnostics saved. No production model or publication was changed."
    )


def main() -> None:
    """Run an explicit search or evaluate phase without downloads or promotion."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    find = commands.add_parser("search")
    find.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "src/config/model_b_search.yaml"
    )
    find.add_argument("--dataset", type=Path)
    find.add_argument("--output-dir", type=Path)
    find.add_argument("--pilot", action="store_true")
    find.add_argument("--dry-run", action="store_true")
    commands.add_parser("evaluate").add_argument("output_dir", type=Path)
    args = parser.parse_args()
    if args.command == "search":
        search(args)
    else:
        evaluate(args.output_dir)
