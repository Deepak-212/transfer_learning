"""Figures, CSV tables and a Markdown summary from atari/results/.

    python -m atari.plot_results

Reads   atari/results/curves/*.csv   (evaluation learning curves)
        atari/results/final/*.csv    (zero-shot and final evaluations)
Writes  atari/results/figures/*.png
        atari/results/all_final_evaluations.csv, learning_curves.csv,
        freeway_summary.csv, shooters_summary.csv, results_summary.md

Error bars: with 2+ seeds, a 95% t-interval over seeds; with 1 seed, the standard
deviation over evaluation episodes (labelled as such on every figure).
"""
import json
import platform
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from atari import configs as C
from experiments.analyse_results import apply_style, mean_ci   # CartPole plotting conventions

FIG_DIR = C.RESULTS_DIR / "figures"
COLORS = {"A1": "#2a78d6", "A3": "#2a78d6", "A2": "#eb6834", "A4": "#7b52c4",
          "B1": "#6b6b6b", "B2": "#2a78d6", "B3": "#1baf7a", "B4": "#eb6834",
          "SRC_AIRRAID": "#2a78d6", "SRC_CARNIVAL": "#1baf7a", "B4_AIRRAID": "#eb6834"}
LABELS = {"A1": "A1 easy only", "A2": "A2 easy → medium → hard", "A3": "A3 = A1 zero-shot", "A4": "A4 hard from scratch",
          "B1": "B1 scratch", "B2": "B2 Air Raid → Demon Attack", "B3": "B3 Carnival → Demon Attack",
          "B4": "B4 Carnival → Air Raid → Demon Attack",
          "SRC_AIRRAID": "Air Raid source (B2)", "SRC_CARNIVAL": "Carnival source (B3, B4)",
          "B4_AIRRAID": "Carnival → Air Raid (B4 stage 2)"}
# Sanity-check reference measured with atari/envs.py (5 seeds): a policy that only presses UP.
ALWAYS_UP = {C.FREEWAY_EASY["name"]: 21.2, C.FREEWAY_HARD["name"]: 0.0}


def _exp(run: str) -> str:
    return run.rsplit("_seed", 1)[0]


def load():
    curves = [pd.read_csv(f) for f in sorted((C.RESULTS_DIR / "curves").glob("*.csv"))]
    finals = [pd.read_csv(f) for f in sorted((C.RESULTS_DIR / "final").glob("*.csv"))]
    curves = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
    finals = pd.concat(finals, ignore_index=True) if finals else pd.DataFrame()
    if not curves.empty:
        curves["experiment"] = curves["run"].map(_exp)
        curves["seed"] = curves["run"].str.rsplit("_seed", n=1).str[1].astype(int)
    return curves, finals


def run_info() -> dict:
    out = {}
    for p in C.CHECKPOINT_DIR.glob("*/run_info.json"):
        out[p.parent.name] = json.loads(p.read_text())
    return out


def load_training_games(run: str) -> pd.DataFrame:
    """Score of every full training game from the Monitor logs. Monitor sits on the raw
    emulator (1 frame per step), so agent steps = frames / 4. A resumed session's log
    (monitor_from_<step>) is placed after its resume step."""
    parts = []
    for path in sorted((C.LOG_DIR / run).glob("monitor*/0.monitor.csv")):
        offset = int(path.parent.name.split("_")[-1]) if path.parent.name.startswith("monitor_from_") else 0
        m = pd.read_csv(path, skiprows=1)
        parts.append(pd.DataFrame({"run": run, "experiment": _exp(run), "agent_step": offset + m["l"].cumsum() / 4,
                                   "score": m["r"], "session_start": offset}))
    if not parts:
        return pd.DataFrame()
    # A killed session kept playing after its last checkpoint; those games were redone after the
    # resume, so each session's log is cut at the step where the next session started.
    starts = sorted(p["session_start"].iloc[0] for p in parts if len(p))
    for i, p in enumerate(parts):
        if len(p):
            nxt = [x for x in starts if x > p["session_start"].iloc[0]]
            if nxt:
                parts[i] = p[p["agent_step"] <= nxt[0]]
    return pd.concat(parts, ignore_index=True).sort_values("agent_step")


def plot_training_games(exps, title, fname, window, stage_lines=None):
    runs = sorted({p.parent.parent.name for p in C.LOG_DIR.glob("*/monitor*/0.monitor.csv")})
    data = pd.concat([load_training_games(r) for r in runs if _exp(r) in exps] or [pd.DataFrame()], ignore_index=True)
    if data.empty:
        return data
    apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for e in exps:
        for run, g in data[data["experiment"] == e].groupby("run"):
            first = True
            for _, seg in g.groupby("session_start"):          # one line per session (gap = lost log)
                ax.plot(seg["agent_step"] / 1000, seg["score"], color=COLORS.get(e), alpha=0.18, lw=0.8)
                ax.plot(seg["agent_step"] / 1000, seg["score"].rolling(window, min_periods=1).mean(), color=COLORS.get(e),
                        label=LABELS.get(e, e) if first and run.endswith("_seed0") else None)
                first = False
    for xs, lab in (stage_lines or []):
        ax.axvline(xs / 1000, color="#eb6834", lw=0.8, ls="--", alpha=0.6)
        ax.text(xs / 1000, ax.get_ylim()[1], f" {lab}", color="#eb6834", fontsize=7, va="top")
    ax.set_xlabel("Training steps (thousands)")
    ax.set_ylabel("Score per training game")
    ax.set_title(f"{title} (faint: each game; line: rolling mean of {window} games)")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    fig.savefig(FIG_DIR / fname)
    plt.close(fig)
    return data


def _band(df):
    """Mean over seeds per step; band = 95% CI over seeds (2+ seeds) or +-1 std over episodes (1 seed)."""
    rows = []
    for step, g in df.groupby("step"):
        if g["seed"].nunique() >= 2:
            m, lo, hi, _ = mean_ci(g["mean_score"])
        else:
            m = g["mean_score"].mean()
            lo, hi = m - g["std_score"].mean(), m + g["std_score"].mean()
        rows.append((step, m, lo, hi))
    a = np.array(rows)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def _band_note(df) -> str:
    n = df["seed"].nunique() if not df.empty else 0
    return f"{n} seed{'s' if n != 1 else ''}; band = " + ("95% CI over seeds" if n >= 2 else "±1 std over evaluation episodes")


def plot_curves(curves, exps, eval_cfg_names, title, fname, stage_lines=None):
    sub_all = curves[curves["experiment"].isin(exps)]
    if sub_all.empty:
        return
    apply_style()
    fig, axes = plt.subplots(1, len(eval_cfg_names), figsize=(5.2 * len(eval_cfg_names), 3.4), squeeze=False)
    for ax, cfg_name in zip(axes[0], eval_cfg_names):
        for e in exps:
            g = sub_all[(sub_all["experiment"] == e) & (sub_all["eval_config"] == cfg_name)]
            if g.empty:
                continue
            x, m, lo, hi = _band(g)
            ax.plot(x / 1000, m, color=COLORS.get(e, "#3d3d3d"), label=LABELS.get(e, e), marker="o", ms=3)
            ax.fill_between(x / 1000, lo, hi, color=COLORS.get(e, "#3d3d3d"), alpha=0.15, lw=0)
        if cfg_name in ALWAYS_UP:
            ax.axhline(ALWAYS_UP[cfg_name], color="#9a9990", lw=1, ls=":", label="'always UP' policy")
        for xs, lab in (stage_lines or []):
            ax.axvline(xs / 1000, color="#eb6834", lw=0.8, ls="--", alpha=0.6)
            ax.text(xs / 1000, ax.get_ylim()[1], f" {lab}", color="#eb6834", fontsize=7, va="top")
        ax.set_title(f"Evaluated on {cfg_name}")
        ax.set_xlabel("Training steps (thousands; 1 step = 4 frames)")
        ax.set_ylabel("Game score (mean of evaluation episodes)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 2 if len(eval_cfg_names) == 1 else 3),
                   bbox_to_anchor=(0.5, -0.16 if len(eval_cfg_names) == 1 else -0.12))
    fig.suptitle(f"{title}  ({_band_note(sub_all)})", y=1.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / fname)
    plt.close(fig)


def _bar_stats(df):
    """(mean, err_low, err_high, n_seeds) for a set of evaluation rows."""
    n = df["seed"].nunique()
    if n >= 2:
        m, lo, hi, _ = mean_ci(df["mean_score"])
        return m, m - lo, hi - m, n
    m, s = df["mean_score"].mean(), df["std_score"].mean()
    return m, s, s, n


def plot_freeway_final(finals):
    apply_style()
    fw = finals[finals["experiment"].isin(["A1", "A2", "A3", "A4"])]
    if fw.empty:
        return None
    has4 = "A4" in set(fw["experiment"])
    groups = [(C.FREEWAY_EASY["name"], [("A1", "final"), ("A2", "final")] + ([("A4", "final")] if has4 else [])),
              (C.FREEWAY_HARD["name"], [("A3", "zero_shot"), ("A2", "final")] + ([("A4", "final")] if has4 else []))]
    short = {"A1": "A1\neasy only", "A2": "A2\nprogressive", "A3": "A3\n= A1 zero-shot", "A4": "A4\nhard only"}
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x, ticks, labels, tops, heads = 0, [], [], [26.0], []
    for cfg_name, bars in groups:
        start = x
        for exp, phase in bars:
            d = fw[(fw["experiment"] == exp) & (fw["phase"] == phase) & (fw["eval_config"] == cfg_name)]
            if not d.empty:
                m, el, eh, n = _bar_stats(d)
                ax.bar(x, max(m, 0.15), color=COLORS[exp], width=0.75, alpha=0.55 if phase == "zero_shot" else 1.0)
                ax.errorbar(x, m, yerr=[[el], [eh]], color="#1a1a19", capsize=3, lw=1)
                ax.scatter([x] * len(d), d["mean_score"], color="#1a1a19", s=10, zorder=3)
                top = max(m + (eh if eh == eh else 0), d["mean_score"].max())
                ax.text(x, top + 0.5, f"{m:.1f}", ha="center", fontsize=8)
                tops.append(top + 2)
            ticks.append(x)
            labels.append(short[exp])
            x += 1
        ref = ALWAYS_UP.get(cfg_name)
        if ref is not None:
            ax.hlines(ref, start - 0.45, x - 0.55, color="#9a9990", lw=1, ls=":",
                      label="'always UP' policy" if start == 0 else None)
        heads.append(((start + x - 1) / 2, cfg_name))
        x += 0.8
    ax.set_xticks(ticks, labels)
    ymax = max(tops) + 2.5
    for xc, cfg_name in heads:
        ax.text(xc, ymax - 1.2, f"Evaluated on {cfg_name}", ha="center", fontsize=8.5, color="#55554f")
    ax.set_ylim(min(0, fw["mean_score"].min() - 1), ymax)
    ax.set_ylabel("Final game score")
    ax.legend(loc="center right")
    ax.set_title(f"Freeway: easy-only (zero-shot on hard) vs progressive{' vs hard-only' if has4 else ''} ({_band_note(fw)})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "freeway_final_comparison.png")
    plt.close(fig)


def plot_shooters_bars(curves, finals):
    apply_style()
    exps = ["B1", "B2", "B3", "B4"]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    width = 0.38
    for i, e in enumerate(exps):
        d_final = finals[(finals["experiment"] == e) & (finals["phase"] == "final")]
        d_zero = finals[(finals["experiment"] == e) & (finals["phase"] == "zero_shot")]   # B1: untrained network
        for j, (d, alpha, lab) in enumerate(((d_zero, 0.45, "before fine-tuning (zero-shot)"), (d_final, 1.0, "after fine-tuning"))):
            if d.empty:
                continue
            m, el, eh, n = _bar_stats(d)
            xx = i + (j - 0.5) * width
            ax.bar(xx, m, width=width * 0.95, color=COLORS[e], alpha=alpha, label=lab if i == 1 else None)
            ax.errorbar(xx, m, yerr=[[el], [eh]], color="#1a1a19", capsize=3, lw=1)
            ax.text(xx, m + eh + 5, f"{m:.0f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(exps)), ["B1 scratch\n(untrained → trained)", "B2 Air Raid\n→ Demon Attack",
                                     "B3 Carnival\n→ Demon Attack", "B4 Carnival → Air Raid\n→ Demon Attack"])
    ax.set_ylabel("Demon Attack score")
    ax.legend(loc="upper left")
    sub = finals[finals["experiment"].isin(exps)]
    ax.set_title(f"Demon Attack: score before and after fine-tuning ({_band_note(sub) if not sub.empty else ''})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "shooters_zero_shot_vs_final.png")
    plt.close(fig)


def summary_tables(curves, finals, info):
    # Freeway
    fw_rows = []
    for (exp, phase, cfg), g in finals[finals["experiment"].isin(["A1", "A2", "A3", "A4"])].groupby(["experiment", "phase", "eval_config"]):
        m, lo, hi, n = mean_ci(g["mean_score"])
        fw_rows.append({"experiment": exp, "phase": phase, "eval_config": cfg, "mean_score": m, "ci95_low": lo, "ci95_high": hi,
                        "std_over_episodes": g["std_score"].mean(), "mean_episode_length": g["mean_length"].mean(),
                        "n_seeds": n, "episodes_per_seed": int(g["n_episodes"].iloc[0]),
                        "train_steps": g["train_steps"].iloc[0], "train_time_min": g["train_time_s"].mean() / 60})
    fw = pd.DataFrame(fw_rows)
    # Shooters
    sh_rows = []
    b1_final = finals[(finals["experiment"] == "B1") & (finals["phase"] == "final")]["mean_score"].mean()
    for exp in ["B1", "B2", "B3", "B4"]:
        g = finals[finals["experiment"] == exp]
        if g.empty:
            continue
        fin = g[g["phase"] == "final"]
        zero = g[g["phase"] == "zero_shot"]["mean_score"]
        steps = {k.rsplit("_seed", 1)[0]: v.get("steps", np.nan) for k, v in info.items()}
        src_steps = {"B1": 0, "B2": steps.get("SRC_AIRRAID", np.nan), "B3": steps.get("SRC_CARNIVAL", np.nan),
                     "B4": steps.get("SRC_CARNIVAL", np.nan) + steps.get("B4_AIRRAID", np.nan)}[exp]
        sh_rows.append({"experiment": exp, "description": LABELS[exp],
                        "zero_shot_score": zero.mean() if len(zero) else np.nan,
                        "final_score": fin["mean_score"].mean(), "final_std_over_episodes": fin["std_score"].mean(),
                        "final_minus_B1_scratch": fin["mean_score"].mean() - b1_final,
                        "mean_episode_length": fin["mean_length"].mean(), "n_seeds": fin["seed"].nunique(),
                        "source_steps": src_steps, "target_steps": fin["train_steps"].iloc[0] if len(fin) else np.nan,
                        "target_train_time_min": fin["train_time_s"].mean() / 60})
    sh = pd.DataFrame(sh_rows)
    return fw, sh


def write_markdown(fw, sh, finals, info, curves=None):
    import ale_py, gymnasium, stable_baselines3, torch
    devices = sorted({v.get("device", "?") for v in info.values()})
    lines = ["# Atari transfer experiments: results summary", "",
             "_Generated by `python -m atari.plot_results` from the files in `atari/results/`. "
             "Every number below comes from those files._", "",
             "## Setup", "",
             f"- Algorithm: Stable-Baselines3 {stable_baselines3.__version__} DQN, `CnnPolicy` (Nature CNN). "
             f"Gymnasium {gymnasium.__version__}, ale-py {ale_py.__version__}, PyTorch {torch.__version__}.",
             f"- Hardware for these runs: {platform.processor() or platform.machine()} CPU, device(s) {', '.join(devices)}.",
             "- Preprocessing: ALE v5 sticky actions (0.25), no-op resets, frame skip 4 with max-pooling, "
             "84×84 grayscale, 4-frame stack; reward clipping and life-loss episodes during training only.",
             "- Evaluation: full games, raw scores, ε = 0.05 greedy policy, fixed evaluation seeds, "
             f"same number of episodes for comparable experiments.",
             "- Training steps per run (1 step = 4 frames): " + ", ".join(
                 f"{k.rsplit('_seed', 1)[0]} {v['steps']:,}" for k, v in sorted(info.items()) if k.endswith("_seed0")) + ".",
             f"- Seeds: {sorted({v['seed'] for v in info.values()})}.", "",
             "## Freeway: difficulty generalisation", "",
             f"Easy = {C.FREEWAY_EASY['name']}, medium = {C.FREEWAY_MEDIUM['name']}, hard = {C.FREEWAY_HARD['name']}. "
             "Chosen with a sanity check: an 'always UP' policy scores 21.2 on easy, 6.6 on medium and 0.0 on hard (5 seeds).", ""]
    if not fw.empty:
        lines += ["| Experiment | Phase | Evaluated on | Mean score | 95% CI (seeds) | Std over episodes | Seeds | Train steps | Train time (min) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for _, r in fw.iterrows():
            ci = "n/a (1 seed)" if r["n_seeds"] < 2 else f"[{r['ci95_low']:.1f}, {r['ci95_high']:.1f}]"
            lines.append(f"| {r['experiment']} | {r['phase']} | {r['eval_config']} | {r['mean_score']:.1f} | {ci} | "
                         f"{r['std_over_episodes']:.1f} | {r['n_seeds']} | {int(r['train_steps']):,} | {r['train_time_min']:.0f} |")
        hard = fw[fw["eval_config"] == C.FREEWAY_HARD["name"]].set_index("experiment")["mean_score"]
        if {"A2", "A3"} <= set(hard.index):
            lines += ["", f"On the hard configuration, the progressively trained agent (A2) scored {hard['A2']:.1f} "
                          f"and the easy-only agent evaluated zero-shot (A3) scored {hard['A3']:.1f}."]
    lines += ["", "## Shooters: cross-game transfer to Demon Attack", "",
              "Transfer method: full copy of the Q-network (3 conv layers, the 512-unit linear layer and the 6-action "
              "output layer) into the online and target networks. All three games use the same six actions in the same "
              "order (NOOP, FIRE, RIGHT, LEFT, RIGHTFIRE, LEFTFIRE); the copy was verified tensor by tensor. "
              "Optimiser state, replay buffer and exploration schedule are not transferred.", ""]
    if not sh.empty:
        lines += ["| Experiment | Zero-shot score | Final score | Final − B1 | Std over episodes | Seeds | Source steps | Target steps |",
                  "|---|---|---|---|---|---|---|---|"]
        for _, r in sh.iterrows():
            lines.append(f"| {r['description']} | {r['zero_shot_score']:.0f} | {r['final_score']:.0f} | "
                         f"{r['final_minus_B1_scratch']:+.0f} | {r['final_std_over_episodes']:.0f} | {r['n_seeds']} | "
                         f"{int(r['source_steps']):,} | {int(r['target_steps']):,} |")
        lines += ["", "B1's zero-shot entry is the untrained network's score (same 5-game protocol). "
                      "Scores are compared only within Demon Attack."]
    lines += ["", "## Caveats", "",
              "- These are pilot budgets chosen to finish on a 2-core CPU; Atari DQN results in the literature use "
              "10–50 million frames. Treat the numbers as a check that the pipeline works and as first indications only.",
              "- With one seed there is no confidence interval across seeds; error bars show variation over evaluation "
              "episodes, which does not capture seed-to-seed variation.",
              "- B4's agent saw two source stages (Carnival, then Air Raid), so it had more total source training than B2/B3.",
              "- A2 trained on the hard configuration for its last third, while A3 never saw it; A3 is the zero-shot reference, "
              "not a budget-matched competitor.", ""]
    lines.insert(len(lines) - 1, "- SB3's DQN takes purely random actions until `learning_starts` (10k steps). All runs share seed 0, "
                                 "so the first 10k training steps of every Demon Attack run are identical, and the transferred "
                                 "policy is not used to collect experience during that time; transfer acts through the starting weights.")
    if curves is not None and not finals.empty:
        diffs = []
        for run, g in finals[finals["phase"] == "final"].groupby("run"):
            for _, r in g.iterrows():
                c = curves[(curves["run"] == run) & (curves["eval_config"] == r["eval_config"])]
                if not c.empty:
                    last = c.sort_values("step").iloc[-1]
                    diffs.append(f"{run} on {r['eval_config']}: {last['mean_score']:.0f} ({int(last['n_episodes'])} games) "
                                 f"vs {r['mean_score']:.0f} ({int(r['n_episodes'])} games)")
        if diffs:
            lines.insert(len(lines) - 1, "- Evaluation noise: the last learning-curve point and the final evaluation use "
                                         "nearly the same weights (at most one gradient update apart) but can differ a lot. "
                                         "Last curve point vs final evaluation: " + "; ".join(diffs) + ". Differences of this "
                                         "size mean single-seed, few-game scores at these budgets should not be over-interpreted.")
    resumed = {k: v["resumed_from"] for k, v in info.items() if v.get("resumed_from")}
    for run, ck in sorted(resumed.items()):
        lines.insert(len(lines) - 1, f"- {run} was interrupted and resumed from `{ck}`. Weights and step count were "
                                     "restored; the replay buffer was not, so it refilled for 10k steps before learning "
                                     "continued. Its training time includes both sessions. The per-game training log of "
                                     "the first session was overwritten when it resumed (fixed in the code since), so "
                                     "`freeway_training_scores.png` shows A2 only after the resume; its evaluation curve covers the whole run.")
    lines += [
              "## Figures", ""]
    for f in sorted(FIG_DIR.glob("*.png")):
        lines.append(f"- `atari/results/figures/{f.name}`")
    (C.RESULTS_DIR / "results_summary.md").write_text("\n".join(lines) + "\n")


def main():
    import argparse
    global FIG_DIR
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="", help="read and write atari/results/<tag>/ (e.g. overnight)")
    tag = p.parse_args().tag
    C.set_output_tag(tag)
    FIG_DIR = C.RESULTS_DIR / "figures"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    curves, finals = load()
    info = run_info()
    if curves.empty:
        print("No results yet.")
        if tag:                          # still report which runs were planned and how far they got
            from atari.overnight_report import write_report
            write_report(curves, finals, info, FIG_DIR)
        return
    curves.to_csv(C.RESULTS_DIR / "learning_curves.csv", index=False)
    if not finals.empty:
        finals.to_csv(C.RESULTS_DIR / "all_final_evaluations.csv", index=False)

    a2_steps = next((v["steps"] for k, v in info.items() if k.startswith("A2_")), None)
    stage_lines = [(a2_steps // 3, "A2 → medium"), (2 * a2_steps // 3, "A2 → hard")] if a2_steps else None
    plot_curves(curves, ["A1", "A2", "A4"], [C.FREEWAY_EASY["name"], C.FREEWAY_HARD["name"]],
                "Freeway learning curves", "freeway_learning_curves.png", stage_lines)
    plot_curves(curves, ["B1", "B2", "B3", "B4"], [C.DEMON_ATTACK["name"]],
                "Demon Attack fine-tuning curves", "shooters_learning_curves.png")
    games = [plot_training_games(["A1", "A2", "A4"], "Freeway training games", "freeway_training_scores.png", 5, stage_lines),
             plot_training_games(["B1", "B2", "B3", "B4"], "Demon Attack training games", "shooters_training_scores.png", 10)]
    games = [g for g in games if not g.empty]
    if games:
        pd.concat(games, ignore_index=True).to_csv(C.RESULTS_DIR / "training_games.csv", index=False)
    plot_curves(curves, ["SRC_AIRRAID", "B4_AIRRAID"], [C.AIR_RAID["name"]], "Source training: Air Raid", "source_airraid_curves.png")
    plot_curves(curves, ["SRC_CARNIVAL"], [C.CARNIVAL["name"]], "Source training: Carnival", "source_carnival_curves.png")
    if not finals.empty:
        plot_freeway_final(finals)
        plot_shooters_bars(curves, finals)
        fw, sh = summary_tables(curves, finals, info)
        fw.to_csv(C.RESULTS_DIR / "freeway_summary.csv", index=False)
        sh.to_csv(C.RESULTS_DIR / "shooters_summary.csv", index=False)
        if tag:
            from atari.overnight_report import write_report
            write_report(curves, finals, info, FIG_DIR)
        else:
            write_markdown(fw, sh, finals, info, curves)
    elif tag:
        from atari.overnight_report import write_report
        write_report(curves, finals, info, FIG_DIR)
    print(f"Wrote figures to {FIG_DIR} and tables + summary to {C.RESULTS_DIR}")


if __name__ == "__main__":
    main()
