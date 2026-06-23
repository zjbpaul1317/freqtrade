"""
Momentum rotation pairlist filter.

Ranks a fixed universe by trend strength using annualized return multiplied by R²,
keeps only the strongest positive-trend pairs, and refreshes the ranking on a
fixed rebalance cadence.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import numpy as np
from pandas import DataFrame

from freqtrade.data.dataprovider import DataProvider
from freqtrade.exchange.exchange_types import Tickers
from freqtrade.plugins.pairlist.IPairList import IPairList, PairlistParameter, SupportsBacktesting
from freqtrade.util.momentum_factor import weighted_regression_momentum_score


logger = logging.getLogger(__name__)


class MomentumRotationPairList(IPairList):
    supports_backtesting = SupportsBacktesting.YES

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self._number_pairs = int(self._pairlistconfig.get("number_assets", 5))
        self._lookback_period = int(self._pairlistconfig.get("lookback_period", 20))
        self._rebalance_days = int(self._pairlistconfig.get("rebalance_days", 7))
        self._atr_period = int(self._pairlistconfig.get("atr_period", 14))
        self._max_atr_pct = float(self._pairlistconfig.get("max_atr_pct", 0.12))
        self._min_score = float(self._pairlistconfig.get("min_score", 0.0))
        self._annualization_days = int(self._pairlistconfig.get("annualization_days", 365))
        self._timeframe = self._pairlistconfig.get("timeframe", self._config["timeframe"])
        self._cached_bucket: int | None = None
        self._cached_pairlist: list[str] = []

        if self._number_pairs < 1:
            raise ValueError("MomentumRotationPairList requires number_assets >= 1")
        if self._lookback_period < 5:
            raise ValueError("MomentumRotationPairList requires lookback_period >= 5")
        if self._rebalance_days < 1:
            raise ValueError("MomentumRotationPairList requires rebalance_days >= 1")
        if self._atr_period < 2:
            raise ValueError("MomentumRotationPairList requires atr_period >= 2")

    def short_desc(self) -> str:
        return (
            f"{self.name} - top {self._number_pairs} pairs by trend score "
            f"every {self._rebalance_days} days."
        )

    @staticmethod
    def description() -> str:
        return (
            "Ranks pairs by annualized return multiplied by R² and keeps only the "
            "strongest positive-trend pairs."
        )

    @staticmethod
    def available_parameters() -> dict[str, PairlistParameter]:
        return {
            "number_assets": {
                "type": "number",
                "default": 5,
                "description": "Number of assets",
                "help": "Number of ranked assets to keep in the pairlist.",
            },
            "lookback_period": {
                "type": "number",
                "default": 20,
                "description": "Lookback Period",
                "help": "Number of candles used to compute the trend score.",
            },
            "rebalance_days": {
                "type": "number",
                "default": 7,
                "description": "Rebalance Days",
                "help": "How often the ranked list should be refreshed.",
            },
            "atr_period": {
                "type": "number",
                "default": 14,
                "description": "ATR Period",
                "help": "ATR lookback used for volatility filtering.",
            },
            "max_atr_pct": {
                "type": "number",
                "default": 0.12,
                "description": "Max ATR Percent",
                "help": "Maximum ATR divided by close allowed for a pair to stay eligible.",
            },
            "min_score": {
                "type": "number",
                "default": 0.0,
                "description": "Minimum Score",
                "help": "Minimum trend score required for a pair to remain eligible.",
            },
            "annualization_days": {
                "type": "number",
                "default": 365,
                "description": "Annualization Days",
                "help": "Number of trading days used to annualize crypto returns.",
            },
            "timeframe": {
                "type": "string",
                "default": "1d",
                "description": "Timeframe",
                "help": "Timeframe used when ranking pairs.",
            },
        }

    def filter_pairlist(self, pairlist: list[str], tickers: Tickers) -> list[str]:
        if not pairlist:
            return []

        bucket = self._current_rebalance_bucket(pairlist)
        if bucket is not None and bucket == self._cached_bucket:
            return self._cached_pairlist.copy()

        ranked_pairs: list[tuple[str, float]] = []
        for pair in pairlist:
            dataframe = self._get_pair_dataframe(pair)
            if dataframe.empty:
                continue
            score = self._calculate_trend_score(dataframe)
            atr_pct = self._calculate_atr_pct(dataframe)
            if score is None or atr_pct is None:
                continue
            if score <= self._min_score or atr_pct > self._max_atr_pct:
                continue
            ranked_pairs.append((pair, score))

        ranked_pairs.sort(key=lambda item: item[1], reverse=True)
        selected = [pair for pair, _ in ranked_pairs[: self._number_pairs]]

        self._cached_bucket = bucket
        self._cached_pairlist = selected.copy()
        return selected

    def _get_dataprovider(self) -> DataProvider | None:
        return self._pairlistmanager._dataprovider

    def _get_pair_dataframe(self, pair: str) -> DataFrame:
        dataprovider = self._get_dataprovider()
        if dataprovider is None:
            return DataFrame()
        return dataprovider.get_pair_dataframe(pair=pair, timeframe=self._timeframe)

    def _current_rebalance_bucket(self, pairlist: list[str]) -> int | None:
        current_backtest_date = self._current_backtest_date()
        if current_backtest_date is not None:
            return current_backtest_date.toordinal() // self._rebalance_days

        latest_candle = self._latest_candle_time(pairlist)
        if latest_candle is None:
            return None
        return latest_candle.toordinal() // self._rebalance_days

    def _current_backtest_date(self) -> datetime | None:
        dataprovider = self._get_dataprovider()
        if dataprovider is None:
            return None
        return dataprovider.current_backtest_date()

    def _latest_candle_time(self, pairlist: list[str]) -> datetime | None:
        for pair in pairlist:
            dataframe = self._get_pair_dataframe(pair)
            if dataframe.empty:
                continue
            latest = dataframe.iloc[-1]["date"]
            if hasattr(latest, "to_pydatetime"):
                latest = latest.to_pydatetime()
            if latest.tzinfo is None:
                latest = latest.replace(tzinfo=timezone.utc)
            return latest
        return None

    def _calculate_trend_score(self, dataframe: DataFrame) -> float | None:
        required_points = self._lookback_period + 1
        closes = dataframe["close"].astype(float).tail(required_points).to_numpy()
        if len(closes) < required_points or np.any(closes <= 0):
            return None

        score, _, _ = weighted_regression_momentum_score(closes, self._annualization_days)
        return score

    def _calculate_atr_pct(self, dataframe: DataFrame) -> float | None:
        if len(dataframe) < self._atr_period + 1:
            return None
        df = dataframe.tail(self._atr_period + 1).copy()
        previous_close = df["close"].shift(1)
        true_range = np.maximum(
            df["high"] - df["low"],
            np.maximum((df["high"] - previous_close).abs(), (df["low"] - previous_close).abs()),
        )
        atr = true_range.tail(self._atr_period).mean()
        last_close = float(df["close"].iloc[-1])
        if last_close <= 0:
            return None
        return float(atr / last_close)
