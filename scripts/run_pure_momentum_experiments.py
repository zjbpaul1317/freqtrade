#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import itertools
import json
import subprocess
import sys
import tempfile
import zipfile
from copy import deepcopy
from pathlib import Path
from typing import Any


REPO_DIR = Path(__file__).resolve().parents[1]
USER_DATA_DIR = REPO_DIR / "user_data"
BASE_CONFIG_PATH = USER_DATA_DIR / "config_pure_momentum_ew_10d_binance.json"
BASE_STRATEGY_PATH = USER_DATA_DIR / "strategies" / "PureMomentumEWRebalance10d.py"
RESULTS_DIR = USER_DATA_DIR / "experiment_results"
BACKTEST_DIR = USER_DATA_DIR / "backtest_results"

BASELINE = {
    "rebalance_days": 10,
    "stoploss": 0.07,
    "portfolio_size": 5,
    "enable_momentum_flip_exit": True,
}

SINGLE_FACTOR_EXPERIMENTS = {
    "rebalance_days": [5, 10, 15, 20],
    "stoploss": [0.05, 0.07, 0.10],
    "portfolio_size": [3, 5, 7],
    "enable_momentum_flip_exit": [True, False],
}

SUMMARY_FIELDS = [
    "variant",
    "rebalance_days",
    "stoploss",
    "portfolio_size",
    "enable_momentum_flip_exit",
    "total_trades",
    "profit_total_pct",
    "profit_total_abs",
    "cagr_pct",
    "sharpe",
    "sortino",
    "calmar",
    "profit_factor",
    "max_drawdown_pct",
    "winrate_pct",
    "expectancy_ratio",
    "trades_per_day",
    "results_zip",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch backtests for pure momentum equal-weight rebalance experiments."
    )
    parser.add_argument(
        "--mode",
        choices=["factor", "grid"],
        default="factor",
        help="Run single-factor tests around the baseline, or a full parameter grid.",
    )
    parser.add_argument(
        "--timerange",
        default="20210101-",
        help="Freqtrade timerange, e.g. 20210101- or 20220101-20241231.",
    )
    parser.add_argument(
        "--timeframe",
        default="1d",
        help="Freqtrade timeframe. Defaults to 1d.",
    )
    parser.add_argument(
        "--data-format",
        default="feather",
        choices=["feather", "parquet", "json", "jsongz"],
        help="OHLCV data format.",
    )
    parser.add_argument(
        "--cache",
        default="none",
        choices=["none", "day", "week", "month"],
        help="Freqtrade backtest cache mode.",
    )
    parser.add_argument(
        "--breakdown",
        default="month",
        choices=["day", "week", "month", "year", "weekday"],
        help="Periodic breakdown in backtest reports.",
    )
    parser.add_argument(
        "--dry-run-wallet",
        type=float,
        default=10000.0,
        help="Starting balance for backtests.",
    )
    parser.add_argument(
        "--download-data",
        action="store_true",
        help="Download data before running backtests.",
    )
    parser.add_argument(
        "--python-bin",
        default=None,
        help="Python executable to use. Defaults to repo .venv/bin/python when present.",
    )
    parser.add_argument(
        "--results-tag",
        default=None,
        help="Optional suffix added to the experiment output directory name.",
    )
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        help="Run only the named variant. Can be passed multiple times.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N experiments after filtering.",
    )
    return parser.parse_args()


def resolve_python_bin(explicit: str | None) -> str:
    if explicit:
        return explicit
    venv_python = REPO_DIR / ".venv" / "bin" / "python"
    if venv_python.exists():
        return str(venv_python)
    return sys.executable


def ensure_environment(python_bin: str) -> None:
    result = subprocess.run(
        [python_bin, "-c", "import rapidjson"],
        cwd=REPO_DIR,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(
            "Missing Python dependency: python-rapidjson. "
            "Create a repo-local virtualenv and install freqtrade first."
        )


def build_experiment_set(mode: str) -> list[dict[str, Any]]:
    experiments: list[dict[str, Any]] = []
    if mode == "factor":
        experiments.append({"variant": "baseline", **BASELINE})
        for key, values in SINGLE_FACTOR_EXPERIMENTS.items():
            for value in values:
                params = deepcopy(BASELINE)
                params[key] = value
                experiments.append({"variant": make_variant_name(params), **params})
    else:
        keys = list(SINGLE_FACTOR_EXPERIMENTS.keys())
        for values in itertools.product(*(SINGLE_FACTOR_EXPERIMENTS[key] for key in keys)):
            params = dict(zip(keys, values, strict=True))
            experiments.append({"variant": make_variant_name(params), **params})

    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for experiment in experiments:
        variant = experiment["variant"]
        if variant in seen:
            continue
        seen.add(variant)
        deduped.append(experiment)
    return deduped


def make_variant_name(params: dict[str, Any]) -> str:
    flip = "flip_on" if params["enable_momentum_flip_exit"] else "flip_off"
    stoploss_pct = int(round(float(params["stoploss"]) * 100))
    return (
        f"pm_ew_rb{params['rebalance_days']}d_"
        f"sl{stoploss_pct}_"
        f"top{params['portfolio_size']}_"
        f"{flip}"
    )


def load_base_config() -> dict[str, Any]:
    return json.loads(BASE_CONFIG_PATH.read_text())


def write_temp_strategy(temp_dir: Path, class_name: str, params: dict[str, Any]) -> Path:
    strategy_path = temp_dir / f"{class_name}.py"
    lines = [
        "from user_data.strategies.PureMomentumEWRebalance10d import PureMomentumEWRebalanceBase",
        "",
        f"class {class_name}(PureMomentumEWRebalanceBase):",
        f"    stoploss = -{float(params['stoploss'])}",
        f"    rebalance_days = {int(params['rebalance_days'])}",
        f"    portfolio_size = {int(params['portfolio_size'])}",
        f"    enable_momentum_flip_exit = {bool(params['enable_momentum_flip_exit'])}",
        "",
    ]
    strategy_path.write_text("\n".join(lines))
    return strategy_path


def write_temp_config(
    temp_dir: Path,
    base_config: dict[str, Any],
    class_name: str,
    params: dict[str, Any],
    args: argparse.Namespace,
) -> Path:
    config = deepcopy(base_config)
    config["strategy"] = class_name
    config["max_open_trades"] = int(params["portfolio_size"])
    config["timeframe"] = args.timeframe
    config["dry_run_wallet"] = args.dry_run_wallet
    config["bot_name"] = class_name

    pairlists = config.get("pairlists", [])
    for pairlist in pairlists:
        if pairlist.get("method") == "MomentumRotationPairList":
            pairlist["number_assets"] = int(params["portfolio_size"])
            pairlist["lookback_period"] = 20
            pairlist["rebalance_days"] = int(params["rebalance_days"])
            pairlist["min_score"] = 0.0
            pairlist["timeframe"] = args.timeframe

    config_path = temp_dir / f"config_{class_name}.json"
    config_path.write_text(json.dumps(config, indent=4))
    return config_path


def maybe_download_data(python_bin: str, args: argparse.Namespace) -> None:
    if not args.download_data:
        return
    run_freqtrade(
        python_bin,
        [
            "download-data",
            "--config",
            str(BASE_CONFIG_PATH),
            "--timeframes",
            args.timeframe,
            "--timerange",
            args.timerange,
            "--data-format-ohlcv",
            args.data_format,
        ],
    )


def run_freqtrade(python_bin: str, freqtrade_args: list[str]) -> None:
    cmd = [python_bin, "-m", "freqtrade", *freqtrade_args]
    subprocess.run(cmd, cwd=REPO_DIR, check=True)


def read_latest_backtest_name() -> str:
    latest = json.loads((BACKTEST_DIR / ".last_result.json").read_text())
    name = latest.get("latest_backtest")
    if not name:
        raise RuntimeError("Could not determine latest backtest result from .last_result.json")
    return name


def parse_backtest_metrics(zip_path: Path, strategy_name: str) -> dict[str, Any]:
    with zipfile.ZipFile(zip_path) as zf:
        json_name = next(
            name for name in zf.namelist() if name.endswith(".json") and "_config" not in name
        )
        payload = json.loads(zf.read(json_name))
    stats = payload["strategy"][strategy_name]
    return {
        "total_trades": stats.get("total_trades"),
        "profit_total_pct": _pct(stats.get("profit_total")),
        "profit_total_abs": stats.get("profit_total_abs"),
        "cagr_pct": _pct(stats.get("cagr")),
        "sharpe": stats.get("sharpe"),
        "sortino": stats.get("sortino"),
        "calmar": stats.get("calmar"),
        "profit_factor": stats.get("profit_factor"),
        "max_drawdown_pct": _pct(stats.get("max_relative_drawdown")),
        "winrate_pct": _pct(stats.get("winrate")),
        "expectancy_ratio": stats.get("expectancy_ratio"),
        "trades_per_day": stats.get("trades_per_day"),
    }


def _pct(value: Any) -> Any:
    if value is None:
        return None
    return float(value) * 100.0


def write_summary_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in SUMMARY_FIELDS})


def write_summary_markdown(rows: list[dict[str, Any]], output_path: Path) -> None:
    ranked = sorted(
        rows,
        key=lambda row: (
            -(row.get("profit_total_pct") or float("-inf")),
            row.get("max_drawdown_pct") or float("inf"),
        ),
    )
    headers = [
        "Variant",
        "Rebalance",
        "Stoploss",
        "TopN",
        "Flip Exit",
        "Profit%",
        "CAGR%",
        "Sharpe",
        "MaxDD%",
        "Winrate%",
        "Trades",
    ]
    lines = [
        "# Pure Momentum Experiment Summary",
        "",
        f"Total experiments: {len(rows)}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in ranked:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["variant"],
                    str(row["rebalance_days"]),
                    f"{int(round(float(row['stoploss']) * 100))}%",
                    str(row["portfolio_size"]),
                    "on" if row["enable_momentum_flip_exit"] else "off",
                    fmt(row.get("profit_total_pct")),
                    fmt(row.get("cagr_pct")),
                    fmt(row.get("sharpe")),
                    fmt(row.get("max_drawdown_pct")),
                    fmt(row.get("winrate_pct")),
                    str(row.get("total_trades")),
                ]
            )
            + " |"
        )
    output_path.write_text("\n".join(lines) + "\n")


def fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def main() -> None:
    args = parse_args()
    python_bin = resolve_python_bin(args.python_bin)
    ensure_environment(python_bin)
    maybe_download_data(python_bin, args)

    experiments = build_experiment_set(args.mode)
    if args.variant:
        wanted = set(args.variant)
        experiments = [experiment for experiment in experiments if experiment["variant"] in wanted]
    if args.limit is not None:
        experiments = experiments[: args.limit]
    if not experiments:
        raise SystemExit("No experiments matched the requested filters.")

    output_name = f"pure_momentum_{args.mode}"
    if args.results_tag:
        output_name = f"{output_name}_{args.results_tag}"
    output_dir = RESULTS_DIR / output_name
    output_dir.mkdir(parents=True, exist_ok=True)

    base_config = load_base_config()
    rows: list[dict[str, Any]] = []

    for index, params in enumerate(experiments, start=1):
        variant = params["variant"]
        class_name = variant.replace("-", "_")
        print(f"[{index}/{len(experiments)}] {variant}", flush=True)

        with tempfile.TemporaryDirectory(prefix="pm-exp-", dir=str(REPO_DIR / "user_data")) as td:
            temp_dir = Path(td)
            write_temp_strategy(temp_dir, class_name, params)
            config_path = write_temp_config(temp_dir, base_config, class_name, params, args)

            run_freqtrade(
                python_bin,
                [
                    "backtesting",
                    "--config",
                    str(config_path),
                    "--strategy",
                    class_name,
                    "--strategy-path",
                    str(temp_dir),
                    "--timeframe",
                    args.timeframe,
                    "--timerange",
                    args.timerange,
                    "--data-format-ohlcv",
                    args.data_format,
                    "--dry-run-wallet",
                    str(args.dry_run_wallet),
                    "--enable-dynamic-pairlist",
                    "--enable-protections",
                    "--cache",
                    args.cache,
                    "--breakdown",
                    args.breakdown,
                    "--export",
                    "trades",
                    "--backtest-directory",
                    str(BACKTEST_DIR),
                    "--notes",
                    variant,
                ],
            )

        latest_name = read_latest_backtest_name()
        latest_zip = BACKTEST_DIR / latest_name
        copied_zip = output_dir / latest_name
        copied_zip.write_bytes(latest_zip.read_bytes())
        metrics = parse_backtest_metrics(copied_zip, class_name)
        row = {
            "variant": variant,
            "rebalance_days": params["rebalance_days"],
            "stoploss": params["stoploss"],
            "portfolio_size": params["portfolio_size"],
            "enable_momentum_flip_exit": params["enable_momentum_flip_exit"],
            "results_zip": copied_zip.name,
            **metrics,
        }
        rows.append(row)

    summary_csv = output_dir / "summary.csv"
    summary_md = output_dir / "summary.md"
    write_summary_csv(rows, summary_csv)
    write_summary_markdown(rows, summary_md)

    print()
    print(f"Saved {len(rows)} experiment results to {output_dir}")
    print(f"Summary CSV: {summary_csv}")
    print(f"Summary MD:  {summary_md}")


if __name__ == "__main__":
    main()
