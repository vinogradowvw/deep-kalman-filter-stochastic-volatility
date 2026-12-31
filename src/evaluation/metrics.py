import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox


def forecast_metrics(r, sigma, log_pred=None):
    """Metrics of the forecasts sigma of the returns r; without log_pred the NLL is that of N(0, sigma^2)."""
    z = r / sigma
    if log_pred is None:
        log_pred = -0.5 * (np.log(2 * np.pi * sigma**2) + z**2)
    return {
        "NLL": -np.mean(log_pred),
        "QLIKE": np.mean(np.log(sigma**2) + z**2),
        "mean z^2": np.mean(z**2),
        "coverage 90%": np.mean(np.abs(z) < 1.645),
        "corr(sigma, |r|)": np.corrcoef(sigma, np.abs(r))[0, 1],
        "LB p-value (10 lags)": acorr_ljungbox(z**2, lags=[10])["lb_pvalue"].iloc[0],
    }


def ewma_sigma(returns, lam=0.94):
    """RiskMetrics EWMA forecasts, from past returns only."""
    return np.sqrt(returns.pow(2).ewm(alpha=1 - lam, adjust=False).mean().shift(1))


def realized_volatility(returns, window=21):
    """RMS of the returns in a centered window: for plots, not a forecast."""
    return returns.pow(2).rolling(window, center=True, min_periods=window // 2 + 1).mean().pow(0.5)
