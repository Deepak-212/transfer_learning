"""Build the standalone Colab notebook from the package source files.

The notebook inlines every module (in dependency order), drops the intra-package
imports and the ``if __name__ == "__main__":`` CLI blocks, and adds setup, run and
analysis cells. Re-run this after editing any module so the two stay identical:

    python scripts/build_notebook.py            # writes notebooks/Transfer_DQN_CartPole.ipynb
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "Transfer_DQN_CartPole.ipynb"
PACKAGES = ("environments", "agents", "training", "transfer", "experiments")

MODULES = [
    ("environments/parametric_cartpole.py", "Parametric CartPole environment"),
    ("agents/q_network.py", "Q-network with named layers"),
    ("agents/replay_buffer.py", "Replay buffer"),
    ("agents/dqn.py", "DQN agent"),
    ("training/evaluate.py", "Greedy evaluation"),
    ("training/loop.py", "Shared training loop"),
    ("training/train_source.py", "Source training"),
    ("training/train_target.py", "Target training"),
    ("transfer/full_transfer.py", "Full transfer"),
    ("transfer/partial_transfer.py", "Partial (layer-wise) transfer"),
    ("transfer/finetuning.py", "Transfer strategies and fine-tuning"),
    ("transfer/curriculum.py", "Curricula over source tasks"),
    ("experiments/environment_configs.py", "Targets and experiment presets"),
    ("experiments/run_experiments.py", "Experiment runner (all phases)"),
    ("experiments/analyse_results.py", "Metrics, statistics and figures"),
    ("experiments/watch_agent.py", "Watching policies (GIFs / live window)"),
]

INTERNAL_IMPORT = re.compile(rf"^from ({'|'.join(PACKAGES)})(\.\w+)* import .*$")


def module_source(rel_path: str) -> str:
    src = (ROOT / rel_path).read_text()
    cut = src.rfind('\nif __name__ == "__main__":')
    if cut != -1:
        src = src[:cut]
    lines, skipping = [], False
    for ln in src.splitlines():
        if skipping:                                   # inside a parenthesised internal import
            skipping = ")" not in ln
            continue
        if INTERNAL_IMPORT.match(ln):
            skipping = ln.rstrip().endswith("(")
            continue
        lines.append(ln)
    for ln in lines:
        if re.match(rf"^\s+from ({'|'.join(PACKAGES)})\b", ln):
            sys.exit(f"{rel_path}: indented internal import cannot be inlined: {ln.strip()}")
    text = "\n".join(lines).strip() + "\n"
    return re.sub(r"\n{3,}", "\n\n\n", text)


def md(text: str):
    return new_markdown_cell(text.strip())


def code(text: str):
    return new_code_cell(text.strip())


def build() -> nbformat.NotebookNode:
    cells = [
        md("""
# Transfer DQN across CartPole dynamics

**Research question.** When does transferring a pretrained DQN improve sample efficiency on a new
environment, and when does it cause negative transfer?

A DQN is trained on nominal CartPole-v1 (the *source*), then reused on *target* tasks where the pole
mass, cart mass, pole half-length or force magnitude has been changed. The observation and action spaces
never change, so the same network can be evaluated or fine-tuned on every task.

| Phase | What happens |
|---|---|
| 0. Source | Train the nominal source DQN, one per seed |
| 1. Zero-shot | Evaluate each source policy on changed dynamics with **no** target training |
| 2. Transfer | Scratch vs full vs partial (layer-wise) transfer, fine-tuned with the same target budget |
| 3. Curriculum | Multi-task source training (random / fixed / reverse / adaptive order) before transfer |

**How to use.** Runtime → *Change runtime type* → **CPU** is enough. Choose a preset in the
configuration cell, then *Runtime → Run all*. Every phase is **resumable**: finished runs are saved
to disk and skipped when you re-run, so a disconnect loses at most the runs in progress. Turn on
`USE_DRIVE` to keep results across Colab sessions.

| Preset | Seeds | What it is for | Time on 2-vCPU Colab (`WORKERS=2`) |
|---|---|---|---|
| `smoke` | 2 | Checks that every cell runs; numbers are meaningless | ~2 min |
| `quick` | 3 | First real look: 4 targets, 3 strategies, 1 curriculum target | ~1 h |
| `standard` | 5 | Core study: 16 single-parameter targets, 5 strategies | several hours |
| `full` | 10 | Whole grid incl. parameter pairs and ablations | split over sessions |

This notebook is generated from the `CartPole_Transfer_Learning/` package by
`scripts/build_notebook.py`. Section 2 contains the package modules verbatim (minus intra-package
imports and command-line entry points).
"""),
        md("## 1. Setup"),
        code("""
# Colab ships PyTorch, NumPy, pandas and Matplotlib; Gymnasium may need installing.
%pip install -q "gymnasium[classic-control]>=1.0"
"""),
        code("""
import os
from pathlib import Path

# ---------------- configuration ----------------
PRESET = os.environ.get("CPT_PRESET", "quick")   # "smoke" | "quick" | "standard" | "full"
WORKERS = 2                                      # parallel processes; Colab CPU runtimes have 2 vCPUs
USE_DRIVE = False                                # True: store checkpoints/results on Google Drive
# ------------------------------------------------

if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = Path("/content/drive/MyDrive/CartPole_Transfer_Learning")
else:
    ROOT = Path(os.environ.get("CPT_ROOT", "CartPole_Transfer_Learning"))
ROOT.mkdir(parents=True, exist_ok=True)
print("Results and checkpoints go to", ROOT.resolve())
"""),
        md("## 2. Implementation\nEach cell below is one module of the package."),
    ]
    for i, (path, title) in enumerate(MODULES, 1):
        cells.append(md(f"### 2.{i} {title} &nbsp; `{path}`"))
        cells.append(code(module_source(path)))

    cells += [
        md("""
## 3. Sanity checks
The source and target tasks differ only in their physics. The table lists the linearised dynamics
of each task in the preset: `unstable_eig` is how fast the pole falls (1/s), `pole_authority` how much
angular acceleration one push gives, and `dynamics_distance` the log-feature distance from nominal
CartPole that the analysis uses as its similarity measure.
"""),
        code("""
import numpy as np
import pandas as pd
import torch

configure_torch(1)
preset = get_preset(PRESET)
print(f"Preset '{preset.name}': seeds={preset.seeds}, source_steps={preset.source_steps}, "
      f"target_budget={preset.target_budget}")
print("Strategies:", preset.strategies)

env = make_cartpole(spec_from_name(preset.targets[0]).params)
obs, _ = env.reset(seed=0)
assert env.observation_space.shape == (4,) and env.action_space.n == 2
print("Example target:", env.unwrapped.get_params())

spec_table([make_spec()] + preset.all_target_specs()).round(3)
"""),
        code("""
# Optional: what the tasks look like (needs pygame, which Colab normally has).
import matplotlib.pyplot as plt
names = ["nominal"] + list(preset.targets)[:3]
try:
    frames = []
    for name in names:
        e = make_cartpole(spec_from_name(name).params, render_mode="rgb_array")
        e.reset(seed=0)
        frames.append(e.render())
        e.close()
except Exception as exc:
    print("Rendering skipped:", exc)
else:
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 2.4))
    for ax, name, frame in zip(np.atleast_1d(axes), names, frames):
        ax.imshow(frame); ax.set_title(name); ax.axis("off")
    plt.show()
"""),
        md("## 4. Phase 0: train the nominal source DQNs"),
        code("""
source_summary = run_source_phase(preset, ROOT, workers=WORKERS)
source_summary
"""),
        code("""
apply_style()
fig, ax = plt.subplots(figsize=(6, 3))
for seed in preset.seeds:
    c = pd.read_csv(source_ckpt_path(ROOT, seed).with_suffix(".curve.csv"))
    ax.plot(c["step"] / 1000, c["eval_return"], lw=1.5, label=f"seed {seed}")
ax.set_xlabel("Source steps (thousands)"); ax.set_ylabel("Greedy return")
ax.set_title("Source training on nominal CartPole-v1 (best checkpoint is kept)")
ax.legend(ncol=5); plt.show()
"""),
        md("## 5. Phase 1: zero-shot transfer\nThe nominal source policy is run greedily on each changed task without any training. An untrained network is the floor."),
        code("""
zeroshot = run_zeroshot_phase(preset, ROOT, workers=WORKERS)
fig = plot_zeroshot(zeroshot); plt.show()
(zeroshot[zeroshot["init"] == "source"]
   .groupby(["sweep_param", "scale"])["mean_return"].mean().unstack(0).round(0))
"""),
        md("## 6. Phase 2: transfer and budgeted fine-tuning\nEvery (target, strategy, seed) run is saved to `results/runs/` as soon as it finishes."),
        code("""
_ = run_transfer_phase(preset, ROOT, workers=WORKERS)
"""),
        md("## 7. Phase 3: curriculum over source tasks (controlled extension)"),
        code("""
_ = run_curriculum_phase(preset, ROOT, workers=WORKERS)
"""),
        md("## 8. Analysis\nMetrics are paired by seed against scratch on the same target. Intervals are 95% t-intervals over seeds; with 2–3 seeds treat them as rough."),
        code("""
res = analyse(ROOT, threshold=preset.threshold, budgets=preset.report_budgets)
for name in ("learning_curves", "gain_vs_distance", "budget_gains_full"):
    if res["figures"].get(name) is not None:
        display(res["figures"][name])
"""),
        code("""
cols = ["target", "strategy", "dynamics_distance", "jumpstart_mean", "auc_gain_mean", "auc_gain_lo",
        "auc_gain_hi", "ttt_gain_mean", "verdict"]
v = res["verdicts"]
v[[c for c in cols if c in v]].sort_values(["target", "strategy"]).round(1)
"""),
        code("""
for name in ("curriculum", "curriculum_curves"):
    if res["figures"].get(name) is not None:
        display(res["figures"][name])
by = res["by_condition"]
by[["target", "strategy", "auc_mean", "auc_lo", "auc_hi", "ttt_censored_mean", "solved_fraction", "n_seeds"]].round(1)
"""),
        md("""
## 9. Watch the agent
Colab has no screen, so episodes are recorded as GIFs (saved in `results/videos/`). Each panel starts
from the same initial state. On your own computer,
`python -m experiments.watch_agent source --target length_x4` opens a live window instead.
"""),
        code("""
from IPython.display import Image as GifImage, display

target, seed = preset.targets[0], preset.seeds[0]
target_params = spec_from_name(target).params
video_dir = ROOT / "results" / "videos"

# Zero-shot: the same nominal source policy on nominal CartPole and on the changed target.
source_agent = load_policy("source", ROOT, seed=seed)
gif, rets = compare_gif([("nominal | source policy", source_agent, NOMINAL_PARAMS),
                         (f"{target} | source policy (zero-shot)", source_agent, target_params)],
                        video_dir / f"zero_shot_{target}_seed{seed}.gif", seed=seed)
print("Returns:", rets)
display(GifImage(filename=str(gif)))
"""),
        code("""
# After fine-tuning: every strategy's final policy on the same target and initial state.
runs = [(f"{target} | {s}", load_policy(s, ROOT, target, seed), target_params) for s in preset.strategies]
gif, rets = compare_gif(runs, video_dir / f"finetuned_{target}_seed{seed}.gif", seed=seed)
print("Returns:", rets)
display(GifImage(filename=str(gif)))
"""),
        md("## 10. Download results"),
        code("""
import shutil
archive = shutil.make_archive("cartpole_transfer_results", "zip", root_dir=ROOT, base_dir="results")   # includes videos/
print("Wrote", archive)
try:
    from google.colab import files
    files.download(archive)
except ImportError:
    pass
"""),
    ]
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.metadata["colab"] = {"provenance": [], "toc_visible": True}
    return nb


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(build(), OUT)
    print(f"Wrote {OUT}")
