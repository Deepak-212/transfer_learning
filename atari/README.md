# Atari transfer experiments (first version)

Stable-Baselines3 DQN with `CnnPolicy` on Atari, in two experiments:

- **A: Freeway, difficulty generalisation.** Train on an easy configuration, then check whether the policy carries over to the hardest one. Compare zero-shot transfer with a fixed easy → medium → hard progression and with training on hard from scratch (A4).
- **B: cross-game transfer to Demon Attack.** Train on Air Raid or Carnival, copy the network into a Demon Attack agent and fine-tune. Compare with training from scratch and with a Carnival → Air Raid → Demon Attack sequence.

Adaptive curricula and other transfer methods are deliberately left for later.

## Files

| File | What it does |
|---|---|
| `configs.py` | Game configurations, DQN hyperparameters, training budgets, evaluation protocol |
| `envs.py` | Builds every environment (ALE v5 + SB3 Atari wrappers + 4-frame stack); `set_flavour` changes Freeway's mode/difficulty mid-run; `python -m atari.envs` prints all spaces and re-checks the Freeway configurations |
| `evaluate.py` | The single evaluation protocol (full games, raw scores, fixed seeds; ε = 0.05 for the pilot budgets, 0 = deterministic for the overnight ones) |
| `transfer.py` | Checks compatibility and copies Q-network weights between games, verifying the copy |
| `train.py` | All experiments (A1–A4, B1–B4 and the source agents), checkpoints, resume |
| `plot_results.py` | Figures, CSV tables and `results/results_summary.md` (`--tag overnight`: `results/overnight/overnight_summary.md`) |
| `overnight.py` | Runs the whole suite as separate jobs in priority order, with retries, a hardware log and a final report. See **OVERNIGHT.md** |
| `check_workstation.py` | Hardware/CUDA/library check, environment check, speed benchmark and runtime estimate before an overnight run |
| `overnight_report.py` | Run status, paired statistics and the Markdown report for a tagged batch (called by `plot_results.py --tag`) |
| `hardware.py` | Hardware and library description stored with every run |
| `results/`, `checkpoints/`, `logs/` | Created by the runs |

`plot_results.py` reuses `apply_style` and `mean_ci` from `experiments/analyse_results.py`, so the figures match the CartPole ones.

## Setup

ale-py needs **Python 3.10 or newer**. The CartPole `.venv` is Python 3.7 and cannot run this, so create a new environment. With Anaconda (Windows PowerShell or Anaconda Prompt):

```powershell
conda create -n atari python=3.11 -y
conda activate atari
pip install -r atari/requirements.txt
python -m atari.envs        # prints the spaces of all four games and the Freeway sanity check
```

On a machine with an NVIDIA GPU, install the CUDA build of PyTorch first (see pytorch.org); `train.py` uses the GPU automatically (`device="auto"`). Run all commands from the `CartPole_Transfer_Learning` folder.

## Commands

```bash
python -m atari.train --exp A1 --seed 0 --budget test          # ~1 min smoke test, numbers meaningless

# Freeway: A1 (easy only), A3 (A1 zero-shot on hard), A2 (progressive), A4 (hard from scratch)
python -m atari.train --exp freeway --seeds 0 1 2 --budget short

# Shooters: B1 scratch, B2 Air Raid->DA, B3 Carnival->DA, B4 Carnival->Air Raid->DA
python -m atari.train --exp shooters --seeds 0 1 2 --budget short

# Single experiments, other budgets, or a custom number of steps
python -m atari.train --exp B2 --seeds 0 --budget gpu
python -m atari.train --exp A2 --seeds 0 --steps 300000

python -m atari.plot_results                                     # figures + CSVs + summary
tensorboard --logdir atari/logs                                  # live training curves
python -m atari.evaluate --model atari/checkpoints/A1_seed0/final.zip --config FREEWAY_HARD --episodes 10
```

Finished runs are skipped, so re-running a command only does what is missing. An interrupted run restarts from its latest checkpoint (every `ckpt_freq` steps). With the `short`/`gpu` budgets the replay buffer is not saved, so it refills with random actions for 10k steps before learning continues; the `overnight` budgets save it with each checkpoint, so a resumed run continues exactly.

**Overnight study:** `python -m atari.check_workstation`, then `python -m atari.overnight --budget overnight --lanes 2` (details, options and outputs in [OVERNIGHT.md](OVERNIGHT.md)). Its outputs go to `results/overnight/`, `checkpoints/overnight/`, `logs/overnight/` (`--tag`), separate from the pilot.

To use both CPU cores, run Freeway and the shooters as two separate processes.

## Configurations

**Freeway.** Mode number is not a difficulty level, so the configurations were chosen with a sanity check (an "always press UP" policy, 5 seeds):

| Role | Mode / difficulty | Always-UP score |
|---|---|---|
| Easy (A1 training, A2 stage 1) | 0 / 0 (default) | 21.2 |
| Medium (A2 stage 2) | 2 / 0 | 6.6 |
| Hard (A2 stage 3, evaluation target) | 2 / 1 | 0.0 |

On the hard setting, running straight up never scores. The agent has to time its crossings.

- **A2** runs as a single SB3 `learn()` call, so the exploration schedule is identical to A1. A callback switches the configuration at 1/3 and 2/3 of the budget, and the new configuration applies from the next game.
- **A3** is the finished A1 model evaluated on hard, with no extra training.
- **A4** trains on hard from scratch with the same budget as A1 and A2.

**Shooters.** Default configuration of Air Raid, Carnival and Demon Attack. All three have the same 6 actions in the same order: NOOP, FIRE, RIGHT, LEFT, RIGHTFIRE, LEFTFIRE.

## Transfer implementation

`transfer.transfer_weights(source, target)` first checks that:

1. the observation shapes match;
2. the action spaces have the same size **and** the same action meanings in the same order;
3. every parameter tensor has the same name and shape.

It then copies these tensors of SB3's Q-network into the target's online and target networks:

| Tensor | Layer |
|---|---|
| `features_extractor.cnn.0` | conv 32×8×8, stride 4 |
| `features_extractor.cnn.2` | conv 64×4×4, stride 2 |
| `features_extractor.cnn.4` | conv 64×3×3, stride 1 |
| `features_extractor.linear.0` | 3136 → 512 |
| `q_net.0` | 512 → 6 actions (output layer) |

That is 1,687,206 parameters, and every tensor is compared with the source after loading. If the action meanings ever differ, the output layer is **not** copied and keeps its random initialisation (conv-feature transfer).

Not transferred: Adam state, the replay buffer and the step counter. Exploration therefore restarts at ε = 1.0, exactly as for scratch.

Each transfer run also records a **zero-shot** score: the transferred network evaluated on Demon Attack before any training.

B4 reuses B3's Carnival source, transfers it to Air Raid, trains there, then transfers to Demon Attack. It therefore has more total source training than B2/B3 (two source stages).

## DQN settings

RL-Zoo Atari settings scaled down for short budgets:

- learning rate 1e-4, batch 32, γ 0.99;
- one update every 4 steps, target network update every 1,000 steps;
- 50k replay buffer with `optimize_memory_usage`, learning starts after 10k steps;
- ε from 1.0 to 0.01 over the first 10% of a run.

SB3's DQN is the standard (non-Double) DQN.

SB3 takes purely random actions until `learning_starts`. For a transferred agent, this means the copied policy is not used to collect experience during its first 10k steps; transfer helps only through the starting weights. With a shared seed, every Demon Attack run is identical for those 10k steps.

## Budgets and hardware

| Budget | Freeway run | Source run | Demon Attack run | Eval every | Episodes per eval / final |
|---|---|---|---|---|---|
| `test` | 3k | 3k | 3k | 1.5k | 1 / 5 |
| `short` | 100k | 50k | 50k | 10k | 3 / 5 |
| `gpu` | 1M | 1M | 500k | 50k | 5 / 5 |
| `overnight` | 1M | 500k | 500k | 100k | 20 / 20, ε = 0 |
| `overnight_small` | 500k | 250k | 250k | 50k | 10 / 20, ε = 0 |

Measured in the development environment (2-core CPU, 8 GB RAM, no GPU):

- DQN trains at about 69 agent steps/s per process (105/s with 2 threads).
- Each process needs about 1.5–2 GB once its 50k replay buffer is full.
- Each run frees its buffer when it finishes. An early version did not, and two buffers in one process got it killed for running out of memory.
- Wall-clock per run at the `short` budget, including evaluations:

| Run | Steps | Time |
|---|---|---|
| A1 | 100k | 30 min |
| A2 | 100k | 26 min |
| Air Raid source | 50k | 11 min |
| Carnival source | 50k | 11 min |
| B1–B4 (Demon Attack) | 50k each | 13–18 min each |

  One seed of everything took about 1.5 h with two processes in parallel.

A resumed run logs its training games to `logs/<run>/monitor_from_<step>/`, so the first session's log is kept.

The `short` budget is a pilot. Atari DQN papers use 10–50 million frames, i.e. 2.5–12.5M agent steps. Use `gpu` (or larger) on Colab or a lab GPU for report-quality results.
