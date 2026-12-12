import pandas as pd
import numpy as np

def get_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Return cleaned dataprice frame
    """
    return prices.dropna()


def calculate_log_returns(prices: pd.DataFrame) -> pd.DataFrame:

    log_returns = np.log(prices / prices.shift(1))
    return log_returns.dropna()


def rate_shock_threshold(yield_change_bps: pd.Series, quantile: float = 0.90,
                         expanding: bool = True, min_periods: int = 252) -> pd.Series:
    """
    Shock threshold (in bps) for every day.

    expanding=True (default): the threshold on day t is the quantile of |yield change| over all
    days BEFORE t (no look-ahead bias). During the warm-up (first `min_periods` days) it is NaN:
    these days can be classified neither as shock nor as normal and should be dropped.
    expanding=False: one threshold from the full sample (old behaviour, uses future information).
    """
    abs_change = yield_change_bps.abs()
    if expanding:
        return abs_change.expanding(min_periods=min_periods).quantile(quantile).shift(1)
    return pd.Series(abs_change.quantile(quantile), index=yield_change_bps.index)


def detect_rate_shock_mask(yield_change_bps: pd.Series, quantile: float = 0.90,
                           expanding: bool = True, min_periods: int = 252) -> pd.Series:
    """
    Returns a boolean mask indicating interest rate shock days.
    Warm-up days (NaN threshold) are False -> drop them with rate_shock_threshold(...).notna().
    """
    threshold = rate_shock_threshold(yield_change_bps, quantile, expanding, min_periods)
    return yield_change_bps.abs() >= threshold  # NaN threshold -> False


def shock_mask_with_lags(shock_mask: pd.Series, lag_days: int = 5) -> pd.Series:
    extended_mask = shock_mask.copy()
    shock_positions = np.where(shock_mask)[0]

    for position in shock_positions:

        end = min(position + lag_days + 1, len(extended_mask))

        extended_mask.iloc[position:end] = True

    return extended_mask


def assign_shock_lags(shock_mask: pd.Series, max_lag: int = 5) -> pd.Series:
    """
    Lag for every day: 0 on a shock day, 1..max_lag on the following days, NaN otherwise (normal).
    A new shock inside a running lag chain restarts the chain at 0.
    """
    lag_series = pd.Series(np.nan, index=shock_mask.index)
    current_lag = None
    for i in range(len(shock_mask)):
        if shock_mask.iloc[i]:
            current_lag = 0
        elif current_lag is not None and current_lag < max_lag:
            current_lag += 1
        else:
            current_lag = None
        lag_series.iloc[i] = current_lag
    return lag_series


def split_returns_by_lag(returns: pd.DataFrame, lag_series: pd.Series, max_lag: int = 5) -> dict:
    """
    Returns {"Normal": ..., "Lag 0": ..., ..., "Lag max_lag": ...}.
    """
    lag_series = lag_series.reindex(returns.index)
    periods = {"Normal": returns[lag_series.isna()]}
    for lag in range(max_lag + 1):
        periods[f"Lag {lag}"] = returns[lag_series == lag]
    return periods


def detect_rate_shocks( yield_change_bps: pd.Series, quantile: float = 0.90, expanding: bool = True) -> pd.Series:
    """
    Returns the yield changes on interest rate shock days.
    """
    shock_mask = detect_rate_shock_mask(yield_change_bps, quantile, expanding=expanding)
    return yield_change_bps[shock_mask]


def average_returns_during_shocks (asset_returns: pd.DataFrame, shock_mask: pd.Series) -> pd.Series:

    aligned_returns, aligned_shocks = asset_returns.align(shock_mask, join = "inner", axis = 0)
    return aligned_returns[aligned_shocks].mean()


def relative_interest_rate_sensitivity (returns: pd.DataFrame, asset_1: str = "NVDA", asset_2: str = "XLI") -> pd.Series:

    """
    Positive means asset_1 outperformed asset_2 and vice versa for negative values
    """
    relative_returns = returns[asset_1] - returns[asset_2]
    return relative_returns.dropna()


def correlation_with_yield_changes (asset_returns: pd.DataFrame, yield_changes_bps: pd. Series) -> pd.Series:

    aligned_returns, aligned_yields = asset_returns.align(yield_changes_bps, join = "inner", axis = 0)
    return aligned_returns.corrwith(aligned_yields)


def calculate_portfolio_returns (returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """
    Daily log return of a daily rebalanced portfolio.
    Log returns cannot be weighted across assets, so they are converted to simple returns,
    weighted, and converted back: r_p = log(1 + sum_i w_i * (exp(r_i) - 1)).
    """
    weights_series = pd.Series(weights)
    returns = returns[weights_series.index]
    simple_returns = np.expm1(returns)
    portfolio_simple_returns = simple_returns.mul(weights_series, axis = 1).sum(axis = 1)
    return np.log1p(portfolio_simple_returns)


def calculate_portfolio_volatility(returns: pd.DataFrame, weights: pd.Series, annualized: bool = True) -> float:
    """
    Volatility of the portfolio log returns (consistent with calculate_performance_metrices).
    """
    portfolio_volatility = calculate_portfolio_returns(returns, weights).std()
    if annualized:
        portfolio_volatility *= np.sqrt(252)
    return portfolio_volatility


def resolve_risk_free_rate(risk_free_rate, index: pd.Index) -> float:
    """
    Annual risk-free rate as a float.
    risk_free_rate may be a constant (e.g. 0.03) or a Series of annual rates in decimals
    (e.g. 10Y yield / 100); a Series is averaged over the dates in `index`.
    """
    if isinstance(risk_free_rate, pd.Series):
        return float(risk_free_rate.reindex(index).mean())
    return float(risk_free_rate)


def sharpe_standard_error(sharpe_ratio_annual: float, n_observations: int) -> float:
    """
    Approximate standard error of an annualized Sharpe ratio (Lo, 2002, iid returns):
    SE_daily = sqrt((1 + 0.5 * SR_daily^2) / N), annualized with sqrt(252).
    """
    if n_observations < 2:
        return np.nan
    sharpe_daily = sharpe_ratio_annual / np.sqrt(252)
    return np.sqrt(252) * np.sqrt((1 + 0.5 * sharpe_daily ** 2) / n_observations)


def optimize_tlt_weight(returns: pd.DataFrame, nvda_weight: float, xli_weight: float,
                        tlt_range: np.ndarray = np.round(np.arange(0, 0.55, 0.05), 2),
                        risk_free_rate: float = 0.0) -> pd.DataFrame:

    results = []
    equity_total = nvda_weight + xli_weight
    if equity_total <= 0:
        raise ValueError("nvda_weight + xli_weight must be positive")

    for tlt_weight in tlt_range:
        remaining_weight = 1 - tlt_weight
        adjusted_nvda_weight = remaining_weight * (nvda_weight / equity_total)
        adjusted_xli_weight = remaining_weight * (xli_weight / equity_total)
        # Increasing TLT reduces NVDA and XLI proportionally to their original weights

        weights = {"NVDA": adjusted_nvda_weight, "XLI": adjusted_xli_weight, "TLT": tlt_weight}

        portfolio_returns = calculate_portfolio_returns(returns, weights)
        metrics = calculate_performance_metrices(portfolio_returns, risk_free_rate)

        results.append({"TLT Weight": tlt_weight, "NVDA Weight": adjusted_nvda_weight, "XLI Weight": adjusted_xli_weight,
                        "Annual Return": metrics["Annual Return"], "Annual Volatility": metrics["Annual Volatility"],
                        "Sharpe Ratio": metrics["Sharpe Ratio"], "Max Drawdown": metrics["Max Drawdown"]})

    return pd.DataFrame(results)


def calculate_performance_metrices(returns: pd.Series, risk_free_rate=0.0) -> dict:
    """
    risk_free_rate: annual constant or Series of annual rates (averaged over the return dates).

    Note: for return subsets that are not consecutive days (e.g. one lag after shocks),
    the annualized values are hypothetical ("as if every day of the year were in this state").
    Max drawdown is only meaningful for consecutive days.
    """
    annual_return = returns.mean() * 252
    annual_volatility = returns.std() * np.sqrt(252)
    rf = resolve_risk_free_rate(risk_free_rate, returns.index)
    sharpe_ratio = (annual_return - rf) / annual_volatility

    cumulative_return = np.exp(returns.sum())-1

    max_drawdown = calculate_max_drawdown(returns)
    return {"Annual Return": annual_return,
        "Annual Volatility": annual_volatility,
        "Sharpe Ratio": sharpe_ratio,
        "Risk-Free Rate": rf,
        "Observations": len(returns),
        "Cumulative Return": cumulative_return,
        "Max Drawdown": max_drawdown}


def calculate_drawdown(returns: pd.Series) -> pd.Series:
    """
    Drawdown series. The running maximum starts at the initial value 1,
    so a loss on the first day is counted as well.
    """
    cumulative_returns = np.exp(returns.cumsum())
    running_max = cumulative_returns.cummax().clip(lower=1.0)
    return cumulative_returns / running_max - 1


def calculate_max_drawdown(returns: pd.Series) -> float:

    return calculate_drawdown(returns).min()


def create_sharpe_matrix(returns: pd.DataFrame, risk_free_rate=0.0):

    sharpe_matrix = pd.DataFrame()

    # Rounded grid avoids float artefacts like 0.15000000000000002 (which created gaps in the grid)
    for nvda_weight in np.round(np.linspace(0, 1, 21), 2):

        row = {}

        for tlt_weight in np.round(np.arange(0, 1 - nvda_weight + 1e-9, 0.05), 2):

            xli_weight = round(1 - nvda_weight - tlt_weight, 2)

            if xli_weight < 0:
                continue

            weights = {"NVDA": nvda_weight, "XLI": xli_weight, "TLT": tlt_weight}

            portfolio_returns = calculate_portfolio_returns(returns, weights)

            metrics = calculate_performance_metrices(portfolio_returns, risk_free_rate)

            sharpe = metrics["Sharpe Ratio"]

            row[tlt_weight] = sharpe

        sharpe_matrix[nvda_weight] = pd.Series(row)

    return sharpe_matrix


def find_optimal_portfolio(sharpe_matrix: pd.DataFrame) -> dict:
    """
    Weights with the highest Sharpe ratio (rows = TLT weight, columns = NVDA weight).
    """
    stacked = sharpe_matrix.stack()  # drops NaN (infeasible weight combinations)
    tlt_weight, nvda_weight = stacked.idxmax()
    return {"Sharpe Ratio": stacked.max(),
            "NVDA": nvda_weight,
            "XLI": round(1 - tlt_weight - nvda_weight, 2),
            "TLT": tlt_weight}
