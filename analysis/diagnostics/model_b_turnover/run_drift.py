"""Compare full and half steps with drift and append new completed Yahoo months."""

# ruff: noqa: E402 -- standalone runner adds the repository's src directory

import argparse
import json
import sys
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_DIR.parents[2] / "src"))

from agents.q_learning import QLearningAgent
from backtesting.drift import drift_baselines, drift_model_paths
from data.loaders import get_configured_tickers, load_config
from data.preprocessing import validate_complete_monthly_index
from data.returns import calculate_equal_weight_return
from data.yahoo import download_close_prices, resample_to_month_end
from experiments.model_b import diagnostic_metrics


def append_months(
    frozen: pd.DataFrame, end_date: pd.Timestamp, config: dict
) -> pd.DataFrame:
    """Append complete months while retaining the original dataset verbatim."""
    last = frozen.index[-1]
    expected = pd.date_range(last, end_date, freq="ME", name=frozen.index.name)
    if len(expected) == 1:
        return frozen
    closes = download_close_prices(
        get_configured_tickers(config),
        start_date=last.replace(day=1).date().isoformat(),
        end_date=(end_date + pd.Timedelta(days=1)).date().isoformat(),
    )
    monthly = resample_to_month_end(
        closes, end_date=(end_date + pd.Timedelta(days=1)).date().isoformat()
    ).reindex(expected)
    if not np.isfinite(monthly.to_numpy()).all() or not (monthly > 0).all().all():
        raise ValueError("a requested month has missing or invalid ticker prices")
    # Require a quote on the last SPY trading date for every equity/ETF component.
    equities = {
        ticker for asset in config["assets"].values() for ticker in asset["tickers"]
    }
    for month, sessions in closes.groupby(closes.index.to_period("M")):
        spy = sessions["SPY"].dropna()
        if (
            spy.empty
            or month.end_time.normalize() - spy.index[-1] > pd.Timedelta(days=7)
            or sessions.loc[spy.index[-1], list(equities)].isna().any()
        ):
            raise ValueError("a component lacks a quote on the final SPY session")
    component_returns = monthly.pct_change().iloc[1:]
    new = pd.DataFrame(index=expected[1:])
    for asset in config["assets"].values():
        r, price = asset["return_column"], asset["price_column"]
        new[r] = calculate_equal_weight_return(component_returns[asset["tickers"]], r)
        new[price] = frozen[price].iloc[-1] * (1 + new[r]).cumprod()
    for column, source in config["macro_sources"].items():
        new[column] = monthly.loc[new.index, source["ticker"]]
    return pd.concat([frozen, new[frozen.columns]])


def run(source: Path, output: Path, as_of: str) -> None:
    """Replay saved agents and report new months separately with continuous holdings."""
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    local_today = datetime.now(ZoneInfo("America/Argentina/Buenos_Aires")).date()
    as_of_date = pd.Timestamp(as_of).date()
    if as_of_date > local_today:
        raise ValueError("as-of must be today or earlier in Buenos Aires")
    end_date = pd.Timestamp(as_of_date).to_period("M").start_time - pd.Timedelta(days=1)
    protocol_bytes = (source / "protocol.json").read_bytes()
    protocol = json.loads(protocol_bytes)
    selection = json.loads((source / "selection.json").read_text())
    if (
        protocol["pilot"]
        or sha256(protocol_bytes).hexdigest() != selection["protocol_sha256"]
    ):
        raise ValueError("source protocol must match a completed full search")
    dataset_path = Path(protocol["dataset"])
    if sha256(dataset_path.read_bytes()).hexdigest() != protocol["dataset_sha256"]:
        raise ValueError("dataset differs from the original search")
    frozen = pd.read_parquet(dataset_path)
    original_end = pd.Timestamp(protocol["test_end"])
    if frozen.index[-1] != original_end or end_date < original_end:
        raise ValueError("source dataset and evaluation cutoff are inconsistent")
    dataset = append_months(frozen, end_date, load_config())
    validate_complete_monthly_index(dataset)
    start = pd.Timestamp(protocol["test_start"])
    settings = protocol["settings"]
    history = dataset.loc[dataset.index < start].iloc[
        -(settings["train_months"] + settings["validation_months"]) :
    ]
    evaluation = dataset.loc[start:]
    comparisons = [
        ("baseline", None, name, path)
        for name, path in drift_baselines(history, evaluation).items()
    ]
    checkpoint_hashes = {}
    for model in ("selected", "reference"):
        for seed in settings["seeds"]:
            checkpoint = source / "models" / f"{model}_{seed}.json"
            checkpoint_hashes[checkpoint.name] = sha256(
                checkpoint.read_bytes()
            ).hexdigest()
            paths = drift_model_paths(
                QLearningAgent.load(checkpoint), history, evaluation
            )
            comparisons.extend(
                (model, seed, rule, path) for rule, path in paths.items()
            )
    reports, traces = [], []
    for model, seed, strategy, path in comparisons:
        labels = {"model": model, "seed": seed, "strategy": strategy}
        traces.append(path.reset_index(names="date").assign(**labels))
        for phase, sample in (
            ("historical_replay", path.loc[:original_end]),
            ("new_months", path.loc[path.index > original_end]),
        ):
            if sample.empty:
                continue
            report = diagnostic_metrics(sample)
            if len(sample) < 12:
                for metric in (
                    "sharpe",
                    "gross_sharpe",
                    "cagr",
                    "sortino",
                    "volatility",
                ):
                    report.pop(metric)
            reports.append({**labels, "phase": phase, "months": len(sample), **report})

    metadata = dict(
        as_of=as_of,
        last_completed_month=end_date.date().isoformat(),
        source=str(source.resolve()),
        original_dataset_sha256=protocol["dataset_sha256"],
        checkpoint_sha256=checkpoint_hashes,
        historical_end=protocol["test_end"],
        new_months=int((evaluation.index > original_end).sum()),
        turnover="half L1 distance from drifted pre-trade weights",
        cost="1.4% of turnover, paid before returns, for all strategies",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".drift-", dir=output.parent) as temporary:
        staging = Path(temporary) / "output"
        staging.mkdir()
        (staging / "protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (staging / "README.md").write_text(
            "# Model B drift results\n\n"
            "See the parent README for the accounting and the baseline definitions.\n\n"
            "`metrics.csv` separates historical replay from new months. `paths.csv` "
            "records weights before trading, after trading and after market returns. "
            "`new_market_months.csv` contains only the appended observations. "
            "`protocol.json` records the cutoff and input hashes.\n"
        )
        pd.DataFrame(reports).to_csv(staging / "metrics.csv", index=False)
        pd.concat(traces, ignore_index=True).to_csv(staging / "paths.csv", index=False)
        dataset.loc[dataset.index > original_end].to_csv(
            staging / "new_market_months.csv"
        )
        staging.rename(output)
    print(f"{output}: {metadata['new_months']} new completed months")


def main() -> None:
    """Run the drift diagnostic as of a Buenos Aires calendar date."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Completed corrected HPO run")
    parser.add_argument("--output", type=Path, default=RUN_DIR / "results_drift")
    parser.add_argument(
        "--as-of",
        default=datetime.now(ZoneInfo("America/Argentina/Buenos_Aires"))
        .date()
        .isoformat(),
    )
    args = parser.parse_args()
    run(args.source, args.output, args.as_of)


if __name__ == "__main__":
    main()
