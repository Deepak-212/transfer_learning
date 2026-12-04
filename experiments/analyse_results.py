"""Metrics, statistics and figures for the transfer experiments.

Per-run metrics (from each evaluation curve)
    zero_shot          greedy return at step 0 (before any target training)
    auc                area under the learning curve divided by the budget (mean return
                       over training, 0-500); the main sample-efficiency metric
    time_to_threshold  first evaluated step with mean return >= threshold (NaN if never)
    ttt_censored       the same, with runs that never reach it set to the budget
    final_return       mean of the last ``final_window`` evaluations
    return_at_<N>      evaluation return at the last evaluation step <= N

Transfer gains are paired by seed against the scratch run on the same target:
    jumpstart = zero_shot - zero_shot_scratch,  auc_gain = auc - auc_scratch,
    ttt_gain  = ttt_scratch - ttt (positive = reached the threshold sooner),
    final_gain, gain_at_<N>.
Intervals are 95% t-intervals over seeds. A (target, strategy) pair is labelled
"negative transfer" when the AUC-gain interval lies entirely below zero, "positive"
when it lies above zero, and "inconclusive" otherwise.

Usage (from the project root):
    python -m experiments.analyse_results --root .
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from environments.parametric_cartpole import PARAM_NAMES
from experiments.environment_configs import PARAM_LABELS, spec_from_name, spec_table

# Strategy colours stay fixed across every figure (colour follows the entity).
STRATEGY_COLORS = {
    "scratch": "#6b6b6b",
    "full": "#2a78d6",
    "partial_first_hidden": "#eb6834",
    "partial_all_hidden": "#1baf7a",
    "partial_all_hidden_frozen": "#eda100",
    "full_low_eps": "#e87ba4",
    "full_keep_buffer": "#008300",
    "curriculum_random": "#6250d6",
    "curriculum_fixed": "#e34948",
    "curriculum_reverse": "#9c6b30",
    "curriculum_adaptive": "#0d366b",
}
STRATEGY_ORDER = list(STRATEGY_COLORS)
TEXT_SECONDARY = "#55554f"
GRID = "#e4e3dd"
_trapezoid = getattr(np, "trapezoid", None) or np.trapz   # NumPy 2 renamed trapz

# Two-sided 95% Student-t critical values by degrees of freedom (avoids a SciPy dependency).
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
        10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110,
        18: 2.101, 19: 2.093, 20: 2.086, 25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980}


def t_crit(df: int) -> float:
    if df <= 0:
        return float("nan")
    for k in sorted(_T95):
        if df <= k:
            return _T95[k]
    return 1.960


def mean_ci(values) -> tuple[float, float, float, int]:
    """Mean and 95% t-interval. Returns (mean, low, high, n)."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return (np.nan, np.nan, np.nan, 0)
    m = float(x.mean())
    if n == 1:
        return (m, np.nan, np.nan, 1)
    half = t_crit(n - 1) * x.std(ddof=1) / math.sqrt(n)
    return (m, m - half, m + half, n)


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": "#bdbcb4", "axes.linewidth": 0.8, "axes.labelcolor": TEXT_SECONDARY,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
        "lines.linewidth": 2.0, "legend.frameon": False, "legend.fontsize": 8,
    })


def _color(strategy: str) -> str:
    return STRATEGY_COLORS.get(strategy, "#3d3d3d")


def _ordered(strategies) -> list[str]:
    s = list(dict.fromkeys(strategies))
    return sorted(s, key=lambda x: STRATEGY_ORDER.index(x) if x in STRATEGY_ORDER else 99)


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def load_curves(root: Path = Path(".")) -> pd.DataFrame:
    files = sorted((Path(root) / "results" / "runs").glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No run files in {Path(root) / 'results' / 'runs'}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def load_targets(root: Path, names) -> pd.DataFrame:
    path = Path(root) / "results" / "targets.csv"
    table = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["target"])
    missing = [n for n in names if n not in set(table["target"])]
    if missing:
        table = pd.concat([table, spec_table([spec_from_name(n) for n in missing])], ignore_index=True)
    return table


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def compute_run_metrics(curves: pd.DataFrame, threshold: float = 475.0, budgets=None,
                        final_window: int = 3) -> pd.DataFrame:
    rows = []
    for rid, g in curves.groupby("run_id", sort=False):
        g = g.sort_values("step")
        steps = g["step"].to_numpy(float)
        rets = g["eval_return"].to_numpy(float)
        budget = float(g["budget"].iloc[0]) if "budget" in g else steps[-1]
        span = steps[-1] - steps[0]
        hit = np.nonzero(rets >= threshold)[0]
        ttt = float(steps[hit[0]]) if len(hit) else np.nan
        row = {
            "run_id": rid, "phase": g["phase"].iloc[0], "target": g["target"].iloc[0],
            "strategy": g["strategy"].iloc[0], "seed": int(g["seed"].iloc[0]), "budget": budget,
            "zero_shot": rets[0] if steps[0] == 0 else np.nan,
            "auc": float(_trapezoid(rets, steps) / span) if span > 0 else float(rets.mean()),
            "time_to_threshold": ttt,
            "ttt_censored": ttt if not np.isnan(ttt) else budget,
            "reached_threshold": bool(len(hit)),
            "final_return": float(rets[-final_window:].mean()),
            "best_return": float(rets.max()),
        }
        for n in budgets or ():
            idx = np.nonzero(steps <= n)[0]
            row[f"return_at_{int(n)}"] = float(rets[idx[-1]]) if len(idx) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def paired_gains(metrics: pd.DataFrame, baseline: str = "scratch") -> pd.DataFrame:
    """Per-seed differences between each strategy and the baseline on the same target."""
    base = metrics[metrics["strategy"] == baseline].set_index(["target", "seed"])
    others = metrics[metrics["strategy"] != baseline]
    at_cols = [c for c in metrics.columns if c.startswith("return_at_")]
    rows = []
    for _, r in others.iterrows():
        key = (r["target"], r["seed"])
        if key not in base.index:
            continue
        b = base.loc[key]
        row = {"target": r["target"], "strategy": r["strategy"], "seed": r["seed"],
               "jumpstart": r["zero_shot"] - b["zero_shot"],
               "auc_gain": r["auc"] - b["auc"],
               "ttt_gain": b["ttt_censored"] - r["ttt_censored"],
               "final_gain": r["final_return"] - b["final_return"]}
        for c in at_cols:
            row[c.replace("return_at_", "gain_at_")] = r[c] - b[c]
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, by: list[str], cols: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        for c in cols:
            m, lo, hi, n = mean_ci(g[c])
            row.update({f"{c}_mean": m, f"{c}_lo": lo, f"{c}_hi": hi})
        row["n_seeds"] = len(g)
        rows.append(row)
    return pd.DataFrame(rows)


def transfer_verdicts(gains: pd.DataFrame, targets: pd.DataFrame | None = None) -> pd.DataFrame:
    gain_cols = [c for c in gains.columns if c not in ("target", "strategy", "seed")]
    v = summarise(gains, ["target", "strategy"], gain_cols)

    def label(r):
        if np.isnan(r["auc_gain_lo"]):
            return "inconclusive (n<2)"
        if r["auc_gain_hi"] < 0:
            return "negative"
        if r["auc_gain_lo"] > 0:
            return "positive"
        return "inconclusive"

    v["verdict"] = v.apply(label, axis=1)
    if targets is not None:
        keep = ["target", "varied", "dynamics_distance", "param_distance", "unstable_eig", "pole_authority"]
        v = v.merge(targets[[c for c in keep if c in targets]], on="target", how="left")
    return v


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def _curve_band(g: pd.DataFrame):
    stats = g.groupby("step")["eval_return"].apply(lambda s: pd.Series(mean_ci(s)[:3], index=["m", "lo", "hi"])).unstack()
    lo = np.clip(stats["lo"].to_numpy(), 0, 500)       # returns live in [0, 500]
    hi = np.clip(stats["hi"].to_numpy(), 0, 500)
    return stats.index.to_numpy(), stats["m"].to_numpy(), lo, hi


def plot_learning_curves(curves: pd.DataFrame, targets=None, strategies=None, ncols: int = 4,
                         threshold: float = 475.0, title: str | None = None):
    """One panel per target: mean greedy return vs target steps, 95% CI band over seeds."""
    apply_style()
    targets = list(dict.fromkeys(targets or curves["target"]))
    strategies = _ordered(strategies or curves["strategy"])
    ncols = min(ncols, len(targets))
    nrows = math.ceil(len(targets) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.5 * nrows), sharey=True, squeeze=False)
    for ax, target in zip(axes.flat, targets):
        sub = curves[curves["target"] == target]
        for strat in strategies:
            g = sub[sub["strategy"] == strat]
            if g.empty:
                continue
            x, m, lo, hi = _curve_band(g)
            ax.plot(x / 1000, m, color=_color(strat), label=strat, lw=2 if strat != "scratch" else 1.6,
                    ls="--" if strat == "scratch" else "-")
            if not np.all(np.isnan(lo)):
                ax.fill_between(x / 1000, lo, hi, color=_color(strat), alpha=0.15, lw=0)
        ax.axhline(threshold, color="#9a9990", lw=0.8, ls=":")
        ax.set_title(target)
        ax.set_ylim(0, 520)
    for ax in axes.flat[len(targets):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Greedy return")
    for ax in axes[-1, :]:
        ax.set_xlabel("Target steps (thousands)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 6), bbox_to_anchor=(0.5, -0.02 - 0.02 * nrows))
    fig.suptitle(title or "Learning curves on target tasks (mean, 95% CI over seeds; dotted = solved threshold)", y=1.01)
    fig.tight_layout()
    return fig


def plot_zeroshot(zs: pd.DataFrame):
    """Zero-shot return of the nominal source policy as each parameter is scaled."""
    apply_style()
    nominal = zs[(zs["sweep_param"] == "nominal")]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 2.8), sharey=True)
    for ax, param in zip(axes, PARAM_NAMES):
        for init, color, ls, label in (("source", "#2a78d6", "-", "Nominal source policy"),
                                       ("random_init", "#6b6b6b", "--", "Untrained network")):
            sub = pd.concat([zs[(zs["sweep_param"] == param) & (zs["init"] == init)],
                             nominal[nominal["init"] == init]])
            stats = sub.groupby("scale")["mean_return"].apply(lambda s: pd.Series(mean_ci(s)[:3], index=["m", "lo", "hi"])).unstack()
            ax.plot(stats.index, stats["m"], color=color, ls=ls, marker="o", ms=4, lw=2 if init == "source" else 1.4, label=label)
            if not stats["lo"].isna().all():
                ax.fill_between(stats.index, stats["lo"].clip(0, 500), stats["hi"].clip(0, 500), color=color, alpha=0.15, lw=0)
        ax.axvline(1.0, color="#9a9990", lw=0.8, ls=":")
        ax.set_xscale("log")
        scales = sorted(zs.loc[zs["sweep_param"] == param, "scale"].unique().tolist() + [1.0])
        ticks = [t for t in (0.1, 0.25, 0.5, 1, 2, 4, 10) if scales[0] <= t <= scales[-1]]
        ax.set_xticks(ticks, [f"{t:g}x" for t in ticks])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("Scale factor vs CartPole-v1")
        ax.set_title(PARAM_LABELS[param])
        ax.set_ylim(0, 520)
    axes[0].set_ylabel("Zero-shot greedy return")
    fig.suptitle("Zero-shot transfer: nominal source policy evaluated on changed dynamics (no target training)", y=1.03)
    fig.tight_layout()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.1))
    return fig


def plot_gain_vs_distance(verdicts: pd.DataFrame, metric: str = "auc_gain", distance: str = "dynamics_distance"):
    """Transfer gain (vs scratch) against the physics-based source-target distance."""
    apply_style()
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for strat in _ordered(verdicts["strategy"]):
        g = verdicts[verdicts["strategy"] == strat]
        yerr = np.vstack([g[f"{metric}_mean"] - g[f"{metric}_lo"], g[f"{metric}_hi"] - g[f"{metric}_mean"]])
        yerr = np.nan_to_num(yerr)
        ax.errorbar(g[distance], g[f"{metric}_mean"], yerr=yerr, fmt="o", ms=6, color=_color(strat),
                    ecolor=_color(strat), elinewidth=1, capsize=2, label=strat, mec="white", mew=1)
    ax.axhline(0, color="#3d3d3d", lw=1)
    ax.set_xlabel("Dynamics distance from source (log-feature space)" if distance == "dynamics_distance" else distance)
    ax.set_ylabel({"auc_gain": "AUC gain vs scratch (return)", "jumpstart": "Jumpstart vs scratch (return)"}.get(metric, metric))
    ax.set_title("Transfer gain vs source-target distance (below 0 = negative transfer)")
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def plot_budget_gains(gains: pd.DataFrame, strategy: str = "full"):
    """Heatmap of the mean return gain over scratch at each target budget, per target."""
    apply_style()
    cols = sorted([c for c in gains.columns if c.startswith("gain_at_")], key=lambda c: int(c.split("_")[-1]))
    g = gains[gains["strategy"] == strategy].groupby("target")[cols].mean()
    if g.empty:
        return None
    lim = max(1.0, float(np.nanmax(np.abs(g.to_numpy()))))
    fig, ax = plt.subplots(figsize=(1.3 * len(cols) + 2.5, 0.38 * len(g) + 1.4))
    im = ax.imshow(g.to_numpy(), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(cols)), [f"{int(c.split('_')[-1]) // 1000}k" if int(c.split('_')[-1]) else "0" for c in cols])
    ax.set_yticks(range(len(g)), g.index)
    ax.grid(False)
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            v = g.iat[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.6 * lim else "#1a1a19")
    ax.set_xlabel("Target steps (budget N)")
    ax.set_title(f"Return gain of '{strategy}' over scratch at budget N (blue = transfer helps)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Return difference")
    fig.tight_layout()
    return fig


def plot_curriculum(metrics: pd.DataFrame, metric: str = "auc"):
    """AUC on each curriculum target for scratch, single-source transfer and each ordering."""
    apply_style()
    targets = list(dict.fromkeys(metrics.loc[metrics["phase"] == "curriculum", "target"]))
    if not targets:
        return None
    fig, axes = plt.subplots(1, len(targets), figsize=(4.2 * len(targets), 3.0), squeeze=False)
    for ax, target in zip(axes[0], targets):
        sub = metrics[metrics["target"] == target]
        strategies = [s for s in _ordered(sub["strategy"]) if s in ("scratch", "full") or s.startswith("curriculum_")]
        for i, strat in enumerate(strategies):
            m, lo, hi, n = mean_ci(sub.loc[sub["strategy"] == strat, metric])
            ax.bar(i, m, color=_color(strat), width=0.7, linewidth=0, zorder=2)
            if not np.isnan(lo):
                lo, hi = max(lo, 0.0), min(hi, 500.0)
                ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], color="#1a1a19", lw=1, capsize=3, zorder=3)
        ax.set_xticks(range(len(strategies)), [s.replace("curriculum_", "curr. ") for s in strategies], rotation=30, ha="right")
        ax.set_title(target)
        ax.set_ylim(0, 520)
        ax.set_axisbelow(True)
        ax.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel("AUC (mean return over training)")
    fig.suptitle("Curriculum over source tasks vs single-source transfer (mean, 95% CI)", y=1.03)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------
def analyse(root: Path = Path("."), threshold: float = 475.0, budgets=(0, 1_000, 5_000, 20_000, 40_000, 50_000),
            show: bool = False) -> dict:
    root = Path(root)
    out_dir = root / "results"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    curves = load_curves(root)
    max_budget = curves["budget"].max()
    budgets = tuple(sorted({b for b in budgets if b <= max_budget} | {int(max_budget)}))
    metrics = compute_run_metrics(curves, threshold, budgets)
    targets = load_targets(root, metrics["target"].unique())
    gains = paired_gains(metrics)
    metric_cols = ["zero_shot", "auc", "ttt_censored", "final_return"] + [f"return_at_{b}" for b in budgets]
    by_condition = summarise(metrics, ["target", "strategy"], metric_cols)
    by_condition["solved_fraction"] = metrics.groupby(["target", "strategy"], sort=False)["reached_threshold"].mean().to_numpy()
    verdicts = transfer_verdicts(gains, targets) if not gains.empty else pd.DataFrame()

    metrics.to_csv(out_dir / "run_metrics.csv", index=False)
    by_condition.to_csv(out_dir / "summary_by_condition.csv", index=False)
    gains.to_csv(out_dir / "transfer_gains_per_seed.csv", index=False)
    if not verdicts.empty:
        verdicts.to_csv(out_dir / "transfer_verdicts.csv", index=False)

    figs = {}
    transfer_curves = curves[curves["phase"] == "transfer"]
    if not transfer_curves.empty:
        figs["learning_curves"] = plot_learning_curves(transfer_curves, threshold=threshold)
    zs_path = out_dir / "zeroshot.csv"
    if zs_path.exists():
        figs["zeroshot"] = plot_zeroshot(pd.read_csv(zs_path))
    if not verdicts.empty and verdicts["dynamics_distance"].notna().any():
        v = verdicts[~verdicts["strategy"].str.startswith("curriculum_")]
        figs["gain_vs_distance"] = plot_gain_vs_distance(v)
        figs["jumpstart_vs_distance"] = plot_gain_vs_distance(v, metric="jumpstart")
    if not gains.empty:
        figs["budget_gains_full"] = plot_budget_gains(gains, "full")
    figs["curriculum"] = plot_curriculum(metrics)
    if (curves["phase"] == "curriculum").any():
        cur_targets = curves.loc[curves["phase"] == "curriculum", "target"].unique()
        figs["curriculum_curves"] = plot_learning_curves(
            curves[curves["target"].isin(cur_targets) & (curves["strategy"].isin(["scratch", "full"]) | curves["strategy"].str.startswith("curriculum_"))],
            threshold=threshold, title="Curriculum targets: learning curves (mean, 95% CI over seeds)")

    for name, fig in figs.items():
        if fig is None:
            continue
        fig.savefig(fig_dir / f"{name}.png")
        if not show:
            plt.close(fig)
    print(f"Wrote metrics to {out_dir} and {sum(f is not None for f in figs.values())} figures to {fig_dir}")
    return {"curves": curves, "metrics": metrics, "by_condition": by_condition, "gains": gains,
            "verdicts": verdicts, "targets": targets, "figures": figs}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Analyse transfer-DQN results")
    p.add_argument("--root", default=".")
    p.add_argument("--threshold", type=float, default=475.0)
    args = p.parse_args()
    res = analyse(Path(args.root), threshold=args.threshold)
    if not res["verdicts"].empty:
        cols = ["target", "strategy", "jumpstart_mean", "auc_gain_mean", "auc_gain_lo", "auc_gain_hi", "verdict"]
        print(res["verdicts"][cols].round(1).to_string(index=False))
