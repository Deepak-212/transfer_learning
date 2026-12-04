"""Status, statistics and the Markdown report for a tagged batch of runs (e.g. overnight).

Called by `python -m atari.plot_results --tag overnight` after the figures are drawn.
Writes into atari/results/<tag>/:
    run_status.csv              every planned run: completed / incomplete (steps reached) / not started
    freeway_comparisons.csv     paired per-seed differences on Freeway with 95% CIs
    shooters_transfer_gains.csv per-seed gains over B1 (zero-shot, final, curve area) with 95% CIs
    hardware_summary.csv        CPU / RAM / GPU use over the run (from hardware_usage.csv)
    figures/shooters_transfer_gain.png
    overnight_summary.md        (named <tag>_summary.md for other tags)
Only runs whose final model AND final evaluation exist enter the result tables.
"""
import json
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from atari import configs as C
from atari.plot_results import COLORS, LABELS, _exp
from experiments.analyse_results import apply_style, mean_ci

EASY, HARD, DA = C.FREEWAY_EASY["name"], C.FREEWAY_HARD["name"], C.DEMON_ATTACK["name"]
EVALUATED = {"A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4"}       # runs with a final-evaluation CSV


def _ci(x) -> str:
    m, lo, hi, n = mean_ci(x)
    if n == 0:
        return "–"
    return f"{m:.1f} [{lo:.1f}, {hi:.1f}]" if n >= 2 else f"{m:.1f} (1 seed, no CI)"


def run_status(info: dict) -> pd.DataFrame:
    plan_path = C.RESULTS_DIR / "run_plan.json"
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else {}
    runs = sorted({r for rs in plan.get("runs", {}).values() for r in rs} | set(info),
                  key=lambda r: (r.split("_seed")[1], r))
    rows = []
    for run in runs:
        exp, seed = _exp(run), int(run.rsplit("_seed", 1)[1])
        d = C.CHECKPOINT_DIR / run
        i = info.get(run, {})
        fin_csv = C.RESULTS_DIR / "final" / f"{run}.csv"
        evaluated = fin_csv.exists() and (exp == "A3" or (pd.read_csv(fin_csv)["phase"] != "zero_shot").any())
        ckpts = sorted(d.glob("ckpt_*_steps.zip"), key=lambda p: int(p.stem.split("_")[1])) if d.exists() else []
        if exp == "A3":
            planned, reached = 0, 0
            status = "completed" if evaluated else "not started"
        else:
            planned = i.get("steps") or plan.get("budget", {}).get(
                "freeway" if exp.startswith("A") else "target" if exp.startswith("B") and "_" not in exp else "source")
            final = (d / "final.zip").exists() and i.get("status") == "completed"
            reached = i.get("steps_completed") or (int(ckpts[-1].stem.split("_")[1]) if ckpts else 0)
            if final and (evaluated or exp not in EVALUATED):
                status = "completed"
            elif final:
                status = "trained, final evaluation missing"
            elif ckpts or i:
                status = "incomplete"
            else:
                status = "not started"
        sessions = i.get("sessions", [])
        rows.append({"run": run, "experiment": exp, "seed": seed, "status": status,
                     "steps_planned": planned, "steps_reached": reached,
                     "sessions": len(sessions), "resumes": max(len(sessions) - 1, 0),
                     "interrupted_sessions": sum(bool(s.get("interrupted")) for s in sessions),
                     "replay_buffer_restored_on_every_resume": all(s.get("buffer_restored", True) for s in sessions[1:]) if len(sessions) > 1 else "",
                     "train_wall_time_h": round(i["wall_time_s"] / 3600, 2) if i.get("wall_time_s") else "",
                     "device": i.get("device", ""),
                     "start": sessions[0]["start"] if sessions else "", "end": sessions[-1].get("end", "") if sessions else ""})
    return pd.DataFrame(rows)


def paired(finals, a, b, cfg, phase_a="final", phase_b="final") -> dict:
    """Per-seed difference a - b on one configuration (only seeds where both exist)."""
    def get(e, ph):
        d = finals[(finals["experiment"] == e) & (finals["phase"] == ph) & (finals["eval_config"] == cfg)]
        return d.set_index("seed")["mean_score"]
    x, y = get(a, phase_a), get(b, phase_b)
    common = sorted(set(x.index) & set(y.index))
    diff = (x.loc[common] - y.loc[common]).values if common else np.array([])
    m, lo, hi, n = mean_ci(diff)
    return {"comparison": f"{a} − {b}", "evaluated_on": cfg, "seeds": ",".join(map(str, common)), "n_seeds": n,
            "mean_difference": m, "ci95_low": lo, "ci95_high": hi, "per_seed": "; ".join(f"{v:+.1f}" for v in diff)}


def curve_area(curves, run, cfg) -> float:
    """Mean evaluation score over all learning-curve points (normalised area under the curve)."""
    c = curves[(curves["run"] == run) & (curves["eval_config"] == cfg)]
    return c["mean_score"].mean() if not c.empty else np.nan


def shooters_gains(curves, finals) -> pd.DataFrame:
    rows = []
    for e in ["B2", "B3", "B4"]:
        for metric, phase in (("zero-shot (jumpstart)", "zero_shot"), ("final", "final")):
            r = paired(finals, e, "B1", DA, phase, phase)
            rows.append({"experiment": e, "metric": metric, **r})
        seeds = sorted(set(finals[(finals["experiment"] == e) & (finals["phase"] == "final")]["seed"])
                       & set(finals[(finals["experiment"] == "B1") & (finals["phase"] == "final")]["seed"]))
        diff = [curve_area(curves, f"{e}_seed{s}", DA) - curve_area(curves, f"B1_seed{s}", DA) for s in seeds]
        m, lo, hi, n = mean_ci(diff)
        rows.append({"experiment": e, "metric": "learning-curve area", "comparison": f"{e} − B1", "evaluated_on": DA,
                     "seeds": ",".join(map(str, seeds)), "n_seeds": n, "mean_difference": m, "ci95_low": lo,
                     "ci95_high": hi, "per_seed": "; ".join(f"{v:+.1f}" for v in diff)})
    return pd.DataFrame(rows)


def plot_gains(gains, fig_dir):
    g = gains[gains["n_seeds"] > 0]
    if g.empty:
        return
    apply_style()
    metrics = ["zero-shot (jumpstart)", "final", "learning-curve area"]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    w = 0.26
    for j, met in enumerate(metrics):
        labelled = False
        for i, e in enumerate(["B2", "B3", "B4"]):
            r = g[(g["experiment"] == e) & (g["metric"] == met)]
            if r.empty:
                continue
            r = r.iloc[0]
            x = i + (j - 1) * w
            ax.bar(x, r["mean_difference"], width=w * 0.92, color=COLORS[e], alpha=(0.45, 1.0, 0.7)[j],
                   hatch=(None, None, "//")[j], edgecolor="white", label=None if labelled else met)
            labelled = True
            if r["n_seeds"] >= 2:
                ax.errorbar(x, r["mean_difference"], yerr=[[r["mean_difference"] - r["ci95_low"]], [r["ci95_high"] - r["mean_difference"]]],
                            color="#1a1a19", capsize=3, lw=1)
    ax.axhline(0, color="#1a1a19", lw=0.8)
    ax.set_xticks(range(3), [LABELS[e].replace(" → ", "\n→ ", 1) for e in ["B2", "B3", "B4"]], fontsize=8)
    ax.set_ylabel("Demon Attack score minus B1 (scratch)")
    n = int(g["n_seeds"].max())
    ax.set_title(f"Transfer gain over training from scratch ({n} seed{'s' if n != 1 else ''}, paired by seed; bars = 95% CI)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=3)
    fig.tight_layout()
    fig.savefig(fig_dir / "shooters_transfer_gain.png")
    plt.close(fig)


def hardware_summary() -> pd.DataFrame:
    p = C.LOG_DIR / "hardware_usage.csv"
    if not p.exists():
        return pd.DataFrame()
    h = pd.read_csv(p)
    if h.empty:
        return pd.DataFrame()
    t = pd.to_datetime(h["time"])
    row = {"first_sample": t.min(), "last_sample": t.max(), "hours_monitored": round((t.max() - t.min()).total_seconds() / 3600, 2),
           "cpu_percent_mean": h["cpu_percent"].mean(), "cpu_percent_max": h["cpu_percent"].max(),
           "ram_used_gb_max": h["ram_used_gb"].max()}
    for col in ("gpu_util_percent", "gpu_mem_used_mb"):
        v = pd.to_numeric(h[col], errors="coerce")
        row[f"{col}_mean"], row[f"{col}_max"] = v.mean(), v.max()
    row["gpu_mem_total_mb"] = pd.to_numeric(h["gpu_mem_total_mb"], errors="coerce").max()
    return pd.DataFrame([row])


def _table(df, cols, fmt=None) -> list:
    fmt = fmt or {}
    out = ["| " + " | ".join(cols.values()) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.get(k, lambda v: "" if pd.isna(v) else str(v))(r[k]) for k in cols) + " |")
    return out


def write_report(curves, finals, info, fig_dir):
    tag = C.OUTPUT_TAG
    plan = json.loads((C.RESULTS_DIR / "run_plan.json").read_text()) if (C.RESULTS_DIR / "run_plan.json").exists() else {}
    status = run_status(info)
    status.to_csv(C.RESULTS_DIR / "run_status.csv", index=False)
    finals = finals if not finals.empty else pd.DataFrame(columns=["experiment", "phase", "eval_config", "seed", "mean_score", "std_score", "n_episodes", "eval_epsilon"])

    fw_cmp = pd.DataFrame([paired(finals, "A2", "A3", HARD, "final", "zero_shot"), paired(finals, "A2", "A4", HARD),
                           paired(finals, "A4", "A3", HARD, "final", "zero_shot"), paired(finals, "A2", "A1", EASY),
                           paired(finals, "A4", "A1", EASY)])
    fw_cmp.to_csv(C.RESULTS_DIR / "freeway_comparisons.csv", index=False)
    gains = shooters_gains(curves, finals) if not curves.empty else pd.DataFrame()
    if not gains.empty:
        gains.to_csv(C.RESULTS_DIR / "shooters_transfer_gains.csv", index=False)
        plot_gains(gains, fig_dir)
    hw_use = hardware_summary()
    if not hw_use.empty:
        hw_use.to_csv(C.RESULTS_DIR / "hardware_summary.csv", index=False)

    hw = plan.get("hardware", {})
    b = plan.get("budget", {})
    gpus = ", ".join(f"{g['name']} ({g['vram_gb']} GB)" for g in hw.get("gpus", []))
    eps = sorted(finals["eval_epsilon"].dropna().unique()) if "eval_epsilon" in finals else []
    L = [f"# Atari transfer experiments: {tag} results", "",
         f"_Generated {datetime.now():%Y-%m-%d %H:%M} by `python -m atari.plot_results --tag {tag}` from `atari/results/{tag}/`, "
         f"`atari/checkpoints/{tag}/` and `atari/logs/{tag}/`. Every number comes from those files. A run counts as completed "
         "only if its final model and final evaluation both exist._", "",
         "## Setup", "",
         f"- Budget `{plan.get('budget_name', '?')}`: Freeway runs {b.get('freeway', 0):,} steps (A2: a third per stage), "
         f"source runs {b.get('source', 0):,}, Demon Attack fine-tuning {b.get('target', 0):,} (1 step = 4 frames). "
         f"Learning-curve evaluation every {b.get('eval_freq', 0):,} steps with {b.get('eval_episodes')} games per configuration; "
         f"final and zero-shot evaluations {b.get('final_episodes')} games.",
         f"- Evaluation: full games, raw scores, ε = {', '.join(f'{e:g}' for e in eps) or '?'} "
         "(deterministic greedy policy; the game itself stays stochastic through sticky actions), fixed evaluation seeds, "
         f"games capped at {b.get('eval_max_frames', 108_000):,} frames ({b.get('eval_max_frames', 108_000) / 3600:.0f} min of play; "
         "Freeway games always end at 8,192 frames).",
         f"- Seeds {plan.get('seeds', '?')}; {plan.get('lanes', '?')} job(s) at a time, {plan.get('threads', '?')} CPU threads per job.",
         f"- Hardware: {hw.get('cpu', '?')} ({hw.get('cpu_logical_cores', '?')} logical cores), {hw.get('ram_total_gb', '?')} GB RAM, "
         f"GPU: {gpus or 'none'}; "
         f"Python {hw.get('python', '?')}, PyTorch {hw.get('torch', '?')} (CUDA {hw.get('cuda_version', '?') if hw.get('cuda_available') else 'not used'}), "
         f"SB3 {hw.get('stable_baselines3', '?')}, Gymnasium {hw.get('gymnasium', '?')}, ale-py {hw.get('ale_py', '?')}.", ""]

    # ---- status
    n_done = int((status["status"] == "completed").sum()) if not status.empty else 0
    L += ["## Run status", "", f"{n_done} of {len(status)} planned runs completed.", ""]
    if not status.empty:
        L += _table(status, {"run": "Run", "status": "Status", "steps_reached": "Steps reached", "steps_planned": "Steps planned",
                             "resumes": "Resumes", "replay_buffer_restored_on_every_resume": "Buffer restored",
                             "train_wall_time_h": "Train time (h)", "device": "Device"},
                    {"steps_reached": lambda v: f"{int(v):,}" if v == v and v != "" else "", "steps_planned": lambda v: f"{int(v):,}" if v == v and v not in ("", None) else ""})
        bad = status[status["status"] != "completed"]
        if not bad.empty:
            L += ["", "Not completed: " + ", ".join(f"{r.run} ({r.status}, {int(r.steps_reached or 0):,} steps)" for r in bad.itertuples()) + "."]
        res = status[status["resumes"] > 0]
        if not res.empty:
            L += ["", "Interrupted and resumed: " + ", ".join(
                f"{r.run} ({r.resumes}×, replay buffer {'restored' if r.replay_buffer_restored_on_every_resume is True else 'NOT always restored: 10k random steps refilled it'})"
                for r in res.itertuples()) + ". Weights, optimiser, step counter and exploration schedule continued from the checkpoint; "
                "games played after the last checkpoint of a killed session were discarded."]
    jobs_p = C.RESULTS_DIR / "job_status.csv"
    if jobs_p.exists():
        j = pd.read_csv(jobs_p)
        open_ = j[j["status"].isin(["running", "pending"])]
        failed = j[~j["status"].isin(["done", "running", "pending"])]
        retried = j[j["attempts"] > 1]
        L += ["", f"Jobs: {int((j['status'] == 'done').sum())} of {len(j)} ended successfully."
              + (f" Retried (crash or kill, then resumed): {', '.join(f'{r.job} ({r.attempts} attempts)' for r in retried.itertuples())}." if not retried.empty else "")
              + (f" Still running or waiting when this report was made: {', '.join(f'{r.job} ({r.status})' for r in open_.itertuples())}." if not open_.empty else "")
              + (f" Failed, blocked, interrupted or not started: {', '.join(f'{r.job} ({r.status})' for r in failed.itertuples())}; see `atari/logs/{tag}/jobs/<job>.txt`." if not failed.empty else "")]

    # ---- Freeway
    L += ["", "## Freeway: difficulty generalisation", "",
          f"Easy = {EASY}, medium = {C.FREEWAY_MEDIUM['name']}, hard = {HARD}. A1 trains on easy; A3 is A1's final model evaluated "
          "on hard without further training; A2 trains easy → medium → hard (equal thirds, one exploration schedule); A4 trains on "
          "hard from scratch. A1, A2 and A4 have the same training budget. Mean over seeds with 95% t-interval.", ""]
    fwf = finals[finals["experiment"].isin(["A1", "A2", "A3", "A4"])]
    if fwf.empty:
        L += ["No completed Freeway evaluation yet."]
    else:
        rows = []
        for (e, ph, cfg), g in fwf.groupby(["experiment", "phase", "eval_config"]):
            rows.append({"e": LABELS[e], "ph": ph, "cfg": cfg, "score": _ci(g["mean_score"]), "seeds": ",".join(map(str, sorted(g["seed"]))),
                         "ep": f"{g['std_score'].mean():.1f}", "n": int(g["n_episodes"].iloc[0])})
        L += _table(pd.DataFrame(rows), {"e": "Experiment", "ph": "Phase", "cfg": "Evaluated on", "score": "Mean score [95% CI]",
                                        "seeds": "Seeds", "ep": "Std over games", "n": "Games per seed"})
        c = fw_cmp[fw_cmp["n_seeds"] > 0]
        if not c.empty:
            L += ["", "Paired differences (same seed):", ""]
            L += _table(c, {"comparison": "Difference", "evaluated_on": "Evaluated on", "mean_difference": "Mean", "ci95_low": "95% CI low",
                            "ci95_high": "95% CI high", "per_seed": "Per seed", "n_seeds": "Seeds"},
                        {k: (lambda v: "" if pd.isna(v) else f"{v:+.1f}") for k in ("mean_difference", "ci95_low", "ci95_high")})
            L += ["", "A CI that excludes 0 indicates a difference beyond seed-to-seed variation; with 3 seeds the intervals are wide."]

    # ---- shooters
    L += ["", "## Cross-game transfer to Demon Attack", "",
          "B1 trains on Demon Attack from scratch. B2/B3 first train a source agent on Air Raid / Carnival with the same source "
          "budget, copy the full Q-network (verified tensor by tensor; all three games share the same 6 actions) and fine-tune with "
          "the same Demon Attack budget as B1. B4 continues B3's Carnival source on Air Raid before Demon Attack (two source stages). "
          "Zero-shot = the transferred network on Demon Attack before any fine-tuning; for B1 it is the untrained network. "
          "Scores are only compared within Demon Attack.", ""]
    shf = finals[finals["experiment"].isin(["B1", "B2", "B3", "B4"])]
    if shf.empty:
        L += ["No completed Demon Attack evaluation yet."]
    else:
        rows = []
        for e in ["B1", "B2", "B3", "B4"]:
            g = shf[shf["experiment"] == e]
            fin = g[g["phase"] == "final"]
            if fin.empty:
                continue
            rows.append({"e": LABELS[e], "z": _ci(g[g["phase"] == "zero_shot"]["mean_score"]), "f": _ci(fin["mean_score"]),
                         "a": _ci([curve_area(curves, f"{e}_seed{s}", DA) for s in sorted(fin["seed"])]),
                         "seeds": ",".join(map(str, sorted(fin["seed"])))})
        L += _table(pd.DataFrame(rows), {"e": "Experiment", "z": "Zero-shot [95% CI]", "f": "Final [95% CI]",
                                        "a": "Mean over learning curve [95% CI]", "seeds": "Seeds"})
        if not gains.empty and (gains["n_seeds"] > 0).any():
            L += ["", "Transfer gain over B1, paired by seed:", ""]
            L += _table(gains[gains["n_seeds"] > 0], {"experiment": "Experiment", "metric": "Metric", "mean_difference": "Mean gain",
                                                      "ci95_low": "95% CI low", "ci95_high": "95% CI high", "per_seed": "Per seed", "n_seeds": "Seeds"},
                        {k: (lambda v: "" if pd.isna(v) else f"{v:+.1f}") for k in ("mean_difference", "ci95_low", "ci95_high")})

    # ---- hardware / runtime
    L += ["", "## Hardware use and runtime", ""]
    if not hw_use.empty:
        r = hw_use.iloc[0]
        gpu = (f"GPU utilisation mean {r['gpu_util_percent_mean']:.0f}% (max {r['gpu_util_percent_max']:.0f}%), GPU memory max "
               f"{r['gpu_mem_used_mb_max']:.0f} of {r['gpu_mem_total_mb']:.0f} MB" if r["gpu_util_percent_mean"] == r["gpu_util_percent_mean"] else "no GPU samples")
        L += [f"- Monitored {r['hours_monitored']} h ({r['first_sample']} to {r['last_sample']}), sampled every minute: CPU mean "
              f"{r['cpu_percent_mean']:.0f}% (max {r['cpu_percent_max']:.0f}%), RAM used max {r['ram_used_gb_max']:.1f} GB; {gpu}."]
    if not status.empty and (status["train_wall_time_h"] != "").any():
        t = pd.to_numeric(status["train_wall_time_h"], errors="coerce")
        L += [f"- Sum of training wall-clock over runs: {t.sum():.1f} h (runs overlap when more than one job runs at a time). "
              "Per-run times are in the status table and `run_status.csv`."]

    L += ["", "## Caveats", "",
          "- Budgets are far below the 10–50M frames of published Atari DQN results; treat results as indications at this budget.",
          "- SB3's DQN acts randomly for the first 10k steps of every run (`learning_starts`), including transferred runs, so transfer "
          "acts through the starting weights, not through early data collection.",
          "- B4 had two source stages, i.e. more total source training than B2/B3.",
          "- With ε = 0, a policy that never fires in Demon Attack neither scores nor dies, so it plays to the evaluation cap "
          "with score 0. Zero scores with full-length games (see `mean_length` in the CSVs, in frames) indicate this.",
          "- A3 is the zero-shot reference, not a budget-matched competitor: A2 and A4 trained on hard, A3 did not.",
          "- Incomplete runs appear in the learning curves up to the step they reached but not in the result tables.", "",
          "## Files", "",
          f"- Figures: " + ", ".join(f"`figures/{f.name}`" for f in sorted(fig_dir.glob('*.png'))),
          "- Tables: " + ", ".join(f"`{f.name}`" for f in sorted(C.RESULTS_DIR.glob('*.csv'))),
          f"- Per-run details: `atari/checkpoints/{tag}/<run>/run_info.json`; job logs: `atari/logs/{tag}/jobs/`.", ""]
    out = C.RESULTS_DIR / f"{tag}_summary.md"
    out.write_text("\n".join(L) + "\n")
    print(f"Wrote {out}")
