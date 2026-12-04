# Transfer DQN across CartPole dynamics

Course project for *Advanced Learning Paradigms for AI/ML*.


**Research question.** When does transferring a pretrained DQN improve sample efficiency on a new
environment, and when does it cause negative transfer?

A DQN is trained on nominal CartPole-v1 (the *source*). It is then evaluated and fine-tuned on
*target* tasks whose pole mass, cart mass, pole half-length or force magnitude differ. The
observation space (x, ẋ, θ, θ̇) and the two actions never change, so the same network can be
reused on every task. Its result is compared with a DQN trained from scratch under the same
target-step budget.

Everything is plain PyTorch + Gymnasium. Stable-Baselines3 is deliberately not used, because
layer-wise transfer needs direct access to the network weights.

---

## Project layout

```
CartPole_Transfer_Learning/
├── environments/
│   └── parametric_cartpole.py   ParametricCartPoleEnv (subclass of Gymnasium's CartPoleEnv),
│                                CartPoleParams, make_cartpole, physics-based task distance
├── agents/
│   ├── q_network.py             MLP with named layers: hidden.0, hidden.1, head
│   ├── replay_buffer.py         NumPy circular buffer (terminated vs truncated handled correctly)
│   └── dqn.py                   DQNAgent + DQNConfig: target net, ε-greedy, Huber loss, Double DQN,
│                                layer freezing, checkpoints (optionally with the replay buffer)
├── training/
│   ├── loop.py                  shared training loop, periodic greedy evaluation, seeding     (added)
│   ├── train_source.py          train + checkpoint a source agent (also a CLI)
│   ├── train_target.py          fine-tune an initialised agent on a target with a step budget
│   └── evaluate.py              greedy evaluation on fixed evaluation episodes
├── transfer/
│   ├── full_transfer.py         copy every weight
│   ├── partial_transfer.py      copy selected layers, re-initialise the rest, optional freezing
│   ├── finetuning.py            strategy registry + build/fine-tune helpers
│   └── curriculum.py            random / fixed / reverse / adaptive source curricula         (added)
├── experiments/
│   ├── environment_configs.py   target definitions and presets (smoke / quick / standard / full)
│   ├── run_experiments.py       runs phases 0-3, parallel and resumable (CLI)
│   ├── analyse_results.py       metrics, paired gains vs scratch, CIs, figures (CLI)
│   └── watch_agent.py           watch policies: live window or (side-by-side) GIFs      (added)
├── scripts/
│   └── build_notebook.py        regenerates the Colab notebook from these modules             (added)
├── notebooks/
│   └── Transfer_DQN_CartPole.ipynb   standalone Colab notebook (generated)
├── checkpoints/                 source/ and curriculum/ checkpoints (created at run time)
├── results/                     runs/*.csv, summaries, figures/ (created at run time)
├── requirements.txt
└── README.md
```

Files marked *(added)* are not in the original plan. `watch_agent.py` replays saved
policies. `loop.py` holds the training loop shared by
source training, fine-tuning and curricula, so it is not duplicated. `curriculum.py` holds the
Phase 3 task samplers.

---

## Quick start

### Local setup in VS Code (Windows)
A virtual environment is not strictly required, but use one: it keeps PyTorch and Gymnasium
versions for this project separate from your other projects. In VS Code, open the
`CartPole_Transfer_Learning` folder (*File → Open Folder*), then open a terminal (*Terminal → New
Terminal*, PowerShell):

```powershell
python --version                 # 3.10 - 3.12 recommended
python -m venv .venv
.venv\Scripts\Activate.ps1       # prompt now starts with (.venv)
python -m pip install --upgrade pip
pip install -r requirements.txt  # on Windows this installs the CPU build of PyTorch
```
If activation is blocked ("running scripts is disabled"), run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again. Then press
*Ctrl+Shift+P → Python: Select Interpreter* and pick `.venv`, so VS Code's terminals and notebooks
use it.

With Anaconda, a conda environment works just as well:
`conda create -n cartpole python=3.11 -y`, then `conda activate cartpole` and
`pip install -r requirements.txt`.

Check the install:
```powershell
python -c "import torch, gymnasium; print(torch.__version__, gymnasium.__version__)"
python -m experiments.run_experiments --preset smoke --phase all      # ~2 min
python -m experiments.analyse_results --root .
```

To use the notebook inside VS Code instead, install the *Jupyter* extension, open
`notebooks/Transfer_DQN_CartPole.ipynb` and choose the `.venv` kernel. On Windows the notebook
runs sequentially; use the command line with `--workers 2` (or more) for parallel runs.

### Colab (no repository needed)
Open `notebooks/Transfer_DQN_CartPole.ipynb` in Colab and pick a CPU runtime. Set `PRESET` in the
configuration cell, then use *Runtime → Run all*. Set `USE_DRIVE = True` to keep results across
sessions. The notebook contains every module verbatim.

### Local / terminal
```bash
pip install -r requirements.txt
cd CartPole_Transfer_Learning

python -m experiments.run_experiments --preset smoke --phase all          # ~2 min pipeline check
python -m experiments.run_experiments --preset quick --phase all --workers 2
python -m experiments.analyse_results --root .                            # tables + figures
```
Individual phases: `--phase source | zeroshot | transfer | curriculum`. To add seeds to a finished
preset, pass `--seeds 0 1 2 3 4`; only the missing runs are trained. `--force` re-runs everything.

Train one source by hand:
```bash
python -m training.train_source --seed 0 --steps 60000 --length 1.0 --out checkpoints/source/long_seed0.pt
```

### Seeing the results
After `python -m experiments.analyse_results --root .`:
- `results/figures/*.png`: open them in VS Code's file explorer. Start with `zeroshot.png`, then
  `learning_curves.png` and `gain_vs_distance.png`.
- `results/transfer_verdicts.csv`: one row per (target, strategy) with jumpstart, AUC gain and its
  95% interval, time-to-threshold gain, and the positive / negative / inconclusive verdict.
- `results/summary_by_condition.csv`: raw metrics per condition. `results/run_metrics.csv`: one row
  per run. `results/runs/*.csv`: every learning curve.

### Watching the agent (simulation)
Source policies are always saved, and every fine-tuned policy is saved to `checkpoints/target/`
(presets with `save_target_checkpoints=True`, all except `full`).
```powershell
# live pygame window: the nominal source policy on nominal CartPole, then on a 4x longer pole
python -m experiments.watch_agent source --target nominal
python -m experiments.watch_agent source --target length_x4

# after fine-tuning: scratch vs transfer on the same target, played one after the other
python -m experiments.watch_agent scratch full --target length_x4 --seed 0

# side-by-side GIF from the same initial state (handy for slides)
python -m experiments.watch_agent scratch full partial_all_hidden --target length_x4 --gif results/videos/length_x4.gif
```
A policy can be `source`, `random`, any strategy name (`scratch`, `full`, `curriculum_fixed`, ...),
or a path to a `.pt` checkpoint. `--seed` picks which run's checkpoint to load and the initial
state. In Colab there is no screen, so the notebook shows GIFs instead.

### Using the pieces directly
```python
from environments.parametric_cartpole import NOMINAL_PARAMS
from training.train_source import train_source
from transfer.finetuning import finetune

agent, _ = train_source(NOMINAL_PARAMS, seed=0, total_steps=60_000, checkpoint_path="checkpoints/src0.pt")
target = NOMINAL_PARAMS.scaled(length=4.0)
scratch = finetune("scratch", None, target, budget=40_000, seed=0)
full = finetune("full", "checkpoints/src0.pt", target, budget=40_000, seed=0)
print(scratch.curve[["step", "eval_return"]].tail(), full.curve[["step", "eval_return"]].tail())
```

---

## Experimental design

### Phases
| Phase | What it does | Output |
|---|---|---|
| 0 Source | Train a DQN on nominal CartPole-v1 for each seed; keep the best-evaluation weights | `checkpoints/source/nominal_seed*.pt`, `results/source_summary.csv` |
| 1 Zero-shot | Run each source policy greedily on a sweep of single-parameter scalings (0.1×–10×) and on all preset targets, with no training. An untrained network gives the floor | `results/zeroshot.csv` |
| 2 Transfer | For every (target, strategy, seed): initialise, fine-tune for the target budget, evaluate every `eval_every` steps | `results/runs/<target>__<strategy>__seed<k>.csv` |
| 3 Curriculum | Train the source on a curriculum of intermediate tasks (same total steps), then use full transfer. Scratch and single-source full baselines run on the same targets | `checkpoints/curriculum/`, `results/runs/*curriculum_*` |

### Transfer strategies (`transfer/finetuning.py`)
| Name | Initialisation |
|---|---|
| `scratch` | Random (baseline) |
| `full` | All source weights |
| `partial_first_hidden` | `hidden.0` from source, rest random |
| `partial_all_hidden` | All hidden layers from source, new Q-value head |
| `partial_all_hidden_frozen` | As above, hidden layers frozen (only the head learns) |
| `full_low_eps` | Full, but exploration starts at ε = 0.1 instead of 1.0 (ablation) |
| `full_keep_buffer` | Full, with the replay buffer pre-filled with source transitions (ablation) |

Every strategy uses the same DQN config, exploration schedule and budget. A fresh Adam optimiser
is always created, because optimiser state is never transferred. Add a strategy by adding one
line to `STRATEGIES`.

### Fairness and reproducibility
- **Paired seeds.** Seed *k* fixes the network initialisation, the replay sampling, exploration,
  training episodes and evaluation episodes. Run seed *k* of every strategy uses source seed *k*.
  The re-initialised layers of a partial transfer are therefore identical to the scratch network
  with the same seed. Gains are computed as per-seed differences against scratch.
- **Fixed evaluation episodes.** Every evaluation of a run uses the same initial states (seeded
  separately from training), so successive curve points are comparable.
- **One run gives every budget.** No schedule depends on the budget: ε-decay, warm-up and target
  updates use fixed step counts. The evaluation at step N of a 40k run is therefore exactly what a
  separate run with budget N would give. "Few-shot at N = 1k / 5k / 20k" is read off the curve
  instead of being trained separately.
- **Resumable and parallel.** Each run writes its own CSV atomically; finished runs are skipped.
  `--workers 2` uses both Colab vCPUs. The CLI and notebook produce identical numbers for the same seeds.

### DQN configuration (`agents/dqn.py`)
Double DQN, MLP 256-256, Adam lr 3e-4, batch 128, buffer 100k, 1k warm-up steps, one update every
2 steps, soft target updates (τ = 0.005), Huber loss, gradient clipping at 10, γ = 0.99. ε decays
linearly from 1.0 to 0.05 over 10k steps.

A 3-seed pilot on nominal CartPole compared this setting with three alternatives: vanilla DQN with
hard target updates, the RL-Zoo CartPole setting, and a lower-lr hard-update variant. This one was
the most stable; it reaches 500 by ~40k steps and stays there on most seeds. DQN on CartPole still
oscillates (a policy at 500 can drop to ~150 and recover). That is why the analysis uses the
learning-curve area and time-to-threshold rather than the final return alone, and why the source
checkpoint keeps the best-evaluation weights. Tune once, then leave the config frozen.

### Metrics (`experiments/analyse_results.py`)
| Metric | Definition |
|---|---|
| Zero-shot | Greedy return at step 0, before any target training |
| Jumpstart | Zero-shot minus scratch's zero-shot (paired by seed) |
| AUC | Area under the evaluation curve ÷ budget, i.e. mean return over training (0–500); the main sample-efficiency metric |
| Time-to-threshold | First evaluation step with return ≥ 475; never-solved runs are censored at the budget for gains |
| Final / asymptotic | Mean of the last 3 evaluations |
| Return at N | Evaluation return at budget N ∈ {0, 1k, 5k, 20k, max} |

Intervals are 95% Student-t intervals over seeds. A (target, strategy) pair is labelled
**negative transfer** when the paired AUC-gain interval lies entirely below 0, **positive** when it
lies entirely above 0, and **inconclusive** otherwise.

### Task similarity
`dynamics_features` linearises the Gymnasium equations about the upright equilibrium. With M =
m_c + m_p and D = l(4/3 − m_p/M), it reports:
- the unstable open-loop eigenvalue √(g/D), i.e. how fast the pole falls;
- the pole authority F/(MD), the angular acceleration from one push;
- the cart authority, the linear acceleration from one push.

`dynamics_distance` is the Euclidean distance between the log features of source and target. The
gain-vs-distance figure tests whether transfer benefit falls off with this physical distance. A
naive log-parameter distance is also saved for comparison.

### Figures (`results/figures/`)
`zeroshot.png`, `learning_curves.png`, `gain_vs_distance.png`, `jumpstart_vs_distance.png`,
`budget_gains_full.png`, `curriculum.png`, `curriculum_curves.png`.

---

## Presets and compute
| Preset | Seeds | Targets × strategies | Wall time, 2 workers |
|---|---|---|---|
| `smoke` | 2 | 2 × 4 + curriculum, tiny budgets | ~2 min (numbers meaningless) |
| `quick` | 3 | 4 × 3 + 1 curriculum target × 3 orderings | ~1 h |
| `standard` | 5 | 16 single-parameter × 5 + 2 curriculum targets | ~4-6 h, resumable |
| `full` | 10 | 28 (incl. pairs) × 7 + 3 curriculum targets | split across sessions |

One 40k-step fine-tuning run takes roughly 1-1.5 min on a single CPU core. Override any preset
field with `get_preset("quick", seeds=(0, 1, 2, 3, 4), target_budget=50_000)`.

### Pilot observation (2 seeds, zero-shot only)
The nominal source policy still scores ~500 over a wide range. Pole mass has no effect even at 10×,
because the pole is only 10% of the total mass. The policy breaks down for force ≤ 0.35×, pole length
≤ 0.25× or ≥ 2×, and cart mass ≥ 2.8×. Small changes such as 0.5× or 2× force are therefore "easy"
targets where transfer should clearly help. The `quick` preset targets the region where zero-shot
performance has collapsed (length ×0.25 and ×4, force ×0.25, cart mass ×4), which is where
negative transfer can appear. Run Phase 1 first and check `zeroshot.png` before committing
compute to the bigger presets.

---

## Extending
- **New target:** any name like `"length_x3"` or `"masscart_x2+force_mag_x0.5"` works in a
  preset's `targets` (parsed by `spec_from_name`).
- **Different source:** call `train_source(CartPoleParams(...), ...)`, then pass that checkpoint to
  `finetune`.
- **TTQL-style transfer (Wang et al., Neurocomputing 2020):** subclass `DQNAgent` and override
  `update()` so the bootstrap target uses the source network while its Bellman error on the
  current batch is below the online network's.
- **Reward or termination changes:** override `step()` in `ParametricCartPoleEnv`. This was
  deliberately left out of the first study.
- After editing any module, run `python scripts/build_notebook.py` to regenerate the notebook.
