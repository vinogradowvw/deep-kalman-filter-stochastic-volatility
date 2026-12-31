import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf

from evaluation.distributions import label_of

# every model has its own color in every notebook; other names take the palette in order
MODEL_COLORS = {"IN-SV": "#257de0", "DKF-SV": "#f47230", "EWMA": "#00b894", "DKF-SV skew-t": "#6a3fd6",
                "MCMC": "#c2185b", "DKF-SV no inputs": "#8d6e00",
                "GRU-SV no inputs": "#00838f", "GRU-SV": "#6d4c41"}
PALETTE = ["#257de0", "#f47230", "#00b894", "#6a3fd6", "#c2185b", "#8d6e00"]
TEXT, MUTED, REFERENCE = "#191919", "#666666", "#8c8c8c"
LEVELS = (0.50, 0.75, 0.90, 0.95, 0.99)


def style(ax, pct=True, grid="y"):
    if pct:
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis=grid, color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bfbfbf")
    ax.tick_params(colors=MUTED, labelsize=9)


def _as_frame(eps):
    """dict of name -> values as a DataFrame with one column per model."""
    if isinstance(eps, pd.DataFrame):
        return eps
    return pd.DataFrame({name: np.asarray(v, dtype=float) if not isinstance(v, pd.Series) else v
                         for name, v in eps.items()})


def _per_model(value, names):
    """A single value for all models, or a dict name -> value."""
    return {n: value[n] for n in names} if isinstance(value, dict) else {n: value for n in names}


def _colors(names, colors):
    colors = {**MODEL_COLORS, **(colors or {})}
    return {n: colors.get(n, PALETTE[i % len(PALETTE)]) for i, n in enumerate(names)}


def _central_coverage(e, dist, level):
    """Share of days with eps inside the central `level` interval of dist."""
    lo, hi = dist.ppf([(1 - level) / 2, (1 + level) / 2])
    return np.mean((e > lo) & (e < hi))


def check_standardized_returns(eps, dist, levels=LEVELS, colors=None, title=None):
    """Compare eps_t = r_t / sigma_t of each model with the distribution it assumes.

    Draws the coverage, a QQ plot and the density; returns the coverage, the share of days in each
    1% tail and the mean of eps^2 (should be 1).
    """
    eps = _as_frame(eps)
    names = list(eps.columns)
    dists = _per_model(dist, names)
    colors = _colors(names, colors)
    values = {n: eps[n].dropna().to_numpy() for n in names}

    table = pd.DataFrame({
        n: {
            **{f"{level:.0%}": _central_coverage(values[n], dists[n], level) for level in levels},
            "below 1%": np.mean(values[n] < dists[n].ppf(0.01)),
            "above 99%": np.mean(values[n] > dists[n].ppf(0.99)),
            "mean eps^2": np.mean(values[n] ** 2),
        }
        for n in names
    }).T
    table.index.name = "model"

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    ax = axes[0]
    nominal = np.linspace(0.01, 0.995, 200)
    ax.plot([0, 1], [0, 1], color=REFERENCE, linestyle="--", linewidth=1.2, label="perfect calibration")
    for n in names:
        ax.plot(nominal, [_central_coverage(values[n], dists[n], p) for p in nominal],
                color=colors[n], linewidth=2, label=n)
    ax.set_xlabel("nominal coverage of the central interval", fontsize=9, color=MUTED)
    ax.set_ylabel("actual share of days inside", fontsize=9, color=MUTED)
    ax.set_title("Coverage of intervals", loc="left", fontsize=12, color=TEXT)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    ax = axes[1]
    lo, hi = 0.0, 0.0
    for n in names:
        e = np.sort(values[n])
        q = dists[n].ppf((np.arange(1, len(e) + 1) - 0.5) / len(e))
        ax.plot(q, e, color=colors[n], linewidth=2, label=n)
        lo, hi = min(lo, q[0], e[0]), max(hi, q[-1], e[-1])
    ax.plot([lo, hi], [lo, hi], color=REFERENCE, linestyle="--", linewidth=1.2, label="perfect fit")
    ax.set_xlabel("quantiles of the assumed distribution", fontsize=9, color=MUTED)
    ax.set_ylabel("quantiles of eps = r / σ̂", fontsize=9, color=MUTED)
    ax.set_title("QQ plot", loc="left", fontsize=12, color=TEXT)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    ax = axes[2]
    bins = np.arange(np.floor(lo) - 0.25, np.ceil(hi) + 0.5, 0.25)
    centers = (bins[1:] + bins[:-1]) / 2
    grid = np.linspace(bins[0], bins[-1], 801)
    references = {label_of(d): d for d in dists.values()}
    for (label, d), ls in zip(references.items(), ["--", ":", "-."]):
        ax.plot(grid, d.pdf(grid), color=REFERENCE, linestyle=ls, linewidth=1.6, label=f"assumed {label}")
    for n in names:
        dens, _ = np.histogram(values[n], bins=bins, density=True)
        ax.plot(centers, np.where(dens > 0, dens, np.nan), color=colors[n], linewidth=1.8,
                marker="o", markersize=3, label=n)
    ax.set_yscale("log")
    ax.set_ylim(0.3 / (len(eps) * 0.25), 1)  # below one day per bin there is nothing to see
    ax.set_xlabel("eps = r / σ̂", fontsize=9, color=MUTED)
    ax.set_ylabel("density (log scale)", fontsize=9, color=MUTED)
    ax.set_title("Histogram against the assumed density", loc="left", fontsize=12, color=TEXT)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    for ax in axes:
        style(ax, pct=False, grid="both")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=MUTED)
    plt.tight_layout()
    plt.show()
    return table


def mean_eps2_by_year(eps):
    """Mean eps^2 per year and model (should be ~1)."""
    eps = _as_frame(eps)
    table = (eps**2).groupby(eps.index.year).mean()
    table.index.name = "year"
    table["days"] = eps.groupby(eps.index.year).size()
    return table


def plot_eps2_acf(eps, returns=None, lags=40, colors=None):
    """ACF of eps^2 (volatility clustering left in the residuals); returns Ljung-Box p-values."""
    eps = _as_frame(eps)
    names = list(eps.columns)
    colors = _colors(names, colors)
    k = np.arange(1, lags + 1)

    fig, ax = plt.subplots(figsize=(10, 3.8))
    series = {}
    if returns is not None:
        series["r² (raw returns)"] = np.asarray(returns, dtype=float) ** 2
        ax.plot(k, acf(series["r² (raw returns)"], nlags=lags)[1:], color=REFERENCE, linewidth=2,
                label="r² (raw returns)")
    for n in names:
        series[n] = eps[n].dropna().to_numpy() ** 2
        ax.plot(k, acf(series[n], nlags=lags)[1:], color=colors[n], linewidth=1.8, marker="o",
                markersize=3, label=f"eps² {n}")
    band = 1.96 / np.sqrt(len(eps))
    ax.axhspan(-band, band, color="#e5e5e5", alpha=0.6, linewidth=0, label="95% band of no correlation")
    ax.axhline(0, color="#bfbfbf", linewidth=0.8)
    ax.set_xlabel("lag, days", fontsize=9, color=MUTED)
    ax.set_ylabel("autocorrelation", fontsize=9, color=MUTED)
    ax.set_title("Autocorrelation of squared standardized returns", loc="left", fontsize=12, color=TEXT)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    style(ax, pct=False, grid="both")
    plt.tight_layout()
    plt.show()

    return pd.DataFrame({
        name: {f"Ljung-Box p, lag {lag}": acorr_ljungbox(x, lags=[lag])["lb_pvalue"].iloc[0] for lag in (10, 20)}
        for name, x in series.items()
    }).T


def plot_elbo(histories, window=50, colors=None):
    """-ELBO per day over the training steps: raw and the mean over `window` steps."""
    names = list(histories)
    colors = _colors(names, colors)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for n in names:
        loss = -pd.Series(histories[n]["elbo"])
        ax.plot(loss.index + 1, loss, color=colors[n], linewidth=0.5, alpha=0.35)
        ax.plot(loss.index + 1, loss.rolling(window).mean(), color=colors[n], linewidth=2,
                label=f"{n} ({window}-step mean)")
    tail = pd.concat([-pd.Series(h["elbo"]).iloc[len(h["elbo"]) // 10:] for h in histories.values()])
    ax.set_ylim(tail.quantile(0.005), tail.quantile(0.995))  # skip the first steps, far above
    ax.set_xlabel("optimization step", fontsize=9, color=MUTED)
    ax.set_ylabel("−ELBO per day (lower is better)", fontsize=9, color=MUTED)
    ax.set_title("Training loss", loc="left", fontsize=12, color=TEXT)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    style(ax, pct=False, grid="both")
    plt.tight_layout()
    plt.show()


def plot_train_val_elbo(history, kl_warmup=None, best_step=None):
    """-ELBO per day on the training and validation days; returns the evaluations."""
    df = pd.DataFrame({
        "step": history["eval_step"],
        "train": -np.asarray(history["train_elbo"]),
        "validation": -np.asarray(history["val_elbo"]),
    }).set_index("step")
    best = df["validation"].idxmin() if best_step is None else best_step

    fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
    shown = df.iloc[1:]  # the first evaluation (step 1) is far above the rest
    for ax, col, color in ((axes[0], "train", PALETTE[0]), (axes[1], "validation", PALETTE[1])):
        ax.plot(shown.index, shown[col], color=color, linewidth=2, marker="o", markersize=3)
        ax.set_title(f"−ELBO per day, {col} days", loc="left", fontsize=12, color=TEXT)
        ax.set_xlabel("optimization step", fontsize=9, color=MUTED)
        if kl_warmup:
            ax.axvline(kl_warmup, color=REFERENCE, linestyle=":", linewidth=1.2, label="end of KL warm-up")
        style(ax, pct=False, grid="both")
    axes[1].axvline(best, color=REFERENCE, linestyle="--", linewidth=1.2, label=f"lowest at step {best}" if best_step is None else f"kept: step {best} (early stopping)")
    axes[1].legend(frameon=False, fontsize=9, loc="upper right")
    axes[0].set_ylabel("−ELBO per day (lower is better)", fontsize=9, color=MUTED)
    plt.tight_layout()
    plt.show()
    df["best"] = df.index == best
    return df
