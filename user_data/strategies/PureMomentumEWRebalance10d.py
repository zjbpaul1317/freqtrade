from __future__ import annotations

from datetime import datetime

from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy
from freqtrade.util.momentum_factor import weighted_regression_momentum_score


class PureMomentumEWRebalanceBase(IStrategy):
    INTERFACE_VERSION = 3
    can_short = False

    timeframe = "1d"
    process_only_new_candles = True
    startup_candle_count = 30

    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False
    use_custom_stoploss = False

    minimal_roi = {"0": 10.0}
    stoploss = -0.07

    order_types = {
        "entry": "limit",
        "exit": "market",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }

    order_time_in_force = {"entry": "GTC", "exit": "GTC"}

    trailing_stop = False

    momentum_window = 20
    rebalance_days = 10
    portfolio_size = 5
    enable_momentum_flip_exit = True

    @property
    def protections(self):
        return [
            {
                "method": "CooldownPeriod",
                "stop_duration_candles": 1,
            }
        ]

    def custom_stake_amount(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_stake: float,
        min_stake: float | None,
        max_stake: float,
        leverage: float,
        entry_tag: str | None,
        side: str,
        **kwargs,
    ) -> float:
        target = proposed_stake / self.portfolio_size
        if min_stake is not None:
            target = max(target, min_stake)
        return min(target, max_stake)

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        scores = dataframe["close"].rolling(self.momentum_window + 1).apply(
            lambda values: weighted_regression_momentum_score(values, 365)[0],
            raw=True,
        )
        annualized_returns = dataframe["close"].rolling(self.momentum_window + 1).apply(
            lambda values: weighted_regression_momentum_score(values, 365)[1],
            raw=True,
        )
        r_squared = dataframe["close"].rolling(self.momentum_window + 1).apply(
            lambda values: weighted_regression_momentum_score(values, 365)[2],
            raw=True,
        )

        dataframe["momentum_score"] = scores
        dataframe["trend_return"] = annualized_returns
        dataframe["trend_r2"] = r_squared
        dataframe["momentum_positive"] = dataframe["momentum_score"] > 0.0
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["enter_long"] = 0
        dataframe["enter_tag"] = None
        dataframe.loc[
            (dataframe["volume"] > 0) & dataframe["momentum_positive"],
            ["enter_long", "enter_tag"],
        ] = (1, "pure_momentum")
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"] = 0
        dataframe["exit_tag"] = None
        if not self.enable_momentum_flip_exit:
            return dataframe
        dataframe.loc[
            (dataframe["volume"] > 0) & (~dataframe["momentum_positive"]),
            ["exit_long", "exit_tag"],
        ] = (1, "momentum_flip")
        return dataframe

    def custom_exit(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> str | bool | None:
        current_whitelist = set(self.dp.current_whitelist())
        if pair not in current_whitelist:
            return "rebalance_out"
        return None


class PureMomentumEWRebalance10d(PureMomentumEWRebalanceBase):
    pass
