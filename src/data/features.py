import numpy as np
import pandas as pd

# Default model inputs. true_range (not range) and log_gap2 see the overnight move, whose share of the
# variance grew after 2018: with them DKF-SV under-predicts sigma less on 2021-2026 (z^2 1.29 -> 1.19).
# log_r2 gives the transition the size of yesterday's return on the scale of h (ret alone is linear in r).
FEATURES = ["gap", "true_range", "volume", "ret", "log_gap2", "log_r2"]

# floor of gap^2 in log_gap2: a gap of 1 bp; without it days with a ~0 gap give log(gap^2) of -30 and less
GAP2_FLOOR = 1e-8

# floor of r^2 in log_r2: the same as in the input of the inference networks (log(r^2 + 1e-8))
R2_FLOOR = 1e-8


def exogenous_features(df: pd.DataFrame, volume_window: int = 60) -> pd.DataFrame:
    """Inputs known at the close of day t; the first volume_window rows are NaN."""
    log_volume = np.log(df["Volume"])
    prev_close = df["Close"].shift()
    gap = np.log(df["Open"] / prev_close)
    high = np.maximum(df["High"], prev_close)
    low = np.minimum(df["Low"], prev_close)
    ret = df["Close"] / prev_close - 1
    return pd.DataFrame({
        "gap": gap,
        "volume": log_volume - log_volume.shift().rolling(volume_window).mean(),
        "ret": ret,
        "true_range": np.log(np.log(high / low)),
        "log_gap2": np.log(gap**2 + GAP2_FLOOR),
        "log_r2": np.log(ret**2 + R2_FLOOR),
    }, index=df.index)
