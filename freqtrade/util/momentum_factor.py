from __future__ import annotations

import numpy as np


def weighted_regression_momentum_score(
    closes: np.ndarray,
    annualization_days: int,
) -> tuple[float, float, float]:
    """
    Calculate momentum score as:
    annualized return * R^2

    Uses weighted linear regression on log prices, with weights increasing
    linearly from 1 to 2 so recent prices matter more.
    Returns (score, annualized_return, r_squared).
    """
    values = np.asarray(closes, dtype=float)
    if len(values) < 2 or np.any(~np.isfinite(values)) or np.any(values <= 0):
        return 0.0, 0.0, 0.0

    log_prices = np.log(values)
    x = np.arange(len(values), dtype=float)
    weights = np.linspace(1.0, 2.0, len(values), dtype=float)

    slope, intercept = np.polyfit(x, log_prices, 1, w=weights)
    fitted = slope * x + intercept

    weighted_mean = float(np.average(log_prices, weights=weights))
    ss_res = float(np.sum(weights * (log_prices - fitted) ** 2))
    ss_tot = float(np.sum(weights * (log_prices - weighted_mean) ** 2))
    r_squared = 0.0 if ss_tot <= 0 else max(0.0, 1.0 - (ss_res / ss_tot))
    annualized_return = float(np.exp(slope * annualization_days) - 1.0)
    score = annualized_return * r_squared
    return score, annualized_return, r_squared
