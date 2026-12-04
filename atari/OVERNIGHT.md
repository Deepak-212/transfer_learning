# Overnight run on the workstation

Everything below runs from the project folder (the one that contains `atari/` and `experiments/`).
The overnight run writes only to `atari/results/overnight/`, `atari/checkpoints/overnight/` and
`atari/logs/overnight/`, so the pilot outputs in `atari/results/` etc. are never read or overwritten.

## 1. Set up (once)

```bash
cd /home/deepak/Deepak/transfer_learning
conda create -n atari python=3.11 -y          # or: python3.11 -m venv .venv-atari && source .venv-atari/bin/activate
conda activate atari
nvidia-smi                                    # is there an NVIDIA GPU? note the CUDA version it shows
# GPU machine: install the CUDA build of PyTorch first (pick the command for your CUDA on pytorch.org), e.g.
#   pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r atari/requirements.txt
```

## 2. Check the machine (about 5 minutes)

```bash
python -m atari.check_workstation --hours 10          # use the hours you actually have
```

It prints CPU, GPU, RAM, VRAM, free disk, Python/CUDA/library versions; checks that all six game
configurations build and that the Freeway "always UP" sanity check gives about 21 / 6.6 / 0; lists
existing runs; **measures** training and evaluation speed with 1 and 2 jobs at once; and estimates
runtime, RAM and disk for the `overnight` and `overnight_small` budgets, ending with a recommended
command. Its report is saved to `atari/results/overnight/workstation_check.json`.

If `cuda_available` is False but `nvidia-smi` works, PyTorch is the CPU build: reinstall it as above.
If `nvidia-smi` itself fails ("couldn't communicate with the NVIDIA driver"), the driver's kernel module
is not loaded, often after a kernel update. Check with `lsmod | grep nvidia` and `dkms status`; usually
`sudo ubuntu-drivers install` (or reinstalling your driver package) and a reboot fixes it.
If 2 jobs give little more total speed than 1, use `--lanes 1`. Use `--lanes 1 2 3` to also try 3.

Optional 5-minute rehearsal of the whole pipeline (numbers meaningless, separate folder):

```bash
python -m atari.overnight --budget overnight_test --tag rehearsal --lanes 2 --threads 1
```

## 3. Start the run

Use the command `check_workstation` recommended, inside `nohup` (or `tmux`) so it survives logging out:

```bash
nohup python -m atari.overnight --budget overnight --lanes 2 --threads 2 > overnight_console.txt 2>&1 &
tail -f overnight_console.txt                        # Ctrl-C only stops tail, not the run
```

| Option | Meaning |
|---|---|
| `--budget overnight` | Freeway 1M steps per run (A2: 333k per stage); sources 500k; Demon Attack 500k; eval every 100k with 20 games; final/zero-shot 20 games; deterministic evaluation (ε = 0), evaluation games capped at 5 min of play (18k frames) |
| `--budget overnight_small` | half of that; eval every 50k with 10 games; final/zero-shot 20 games |
| `--scale 0.5` | multiply all training steps (and eval/checkpoint intervals) by 0.5; recorded in `run_plan.json` |
| `--lanes N` | jobs at the same time (each needs about 2.5 GB RAM and 1.5 GB disk for its replay-buffer checkpoint) |
| `--stop-at 08:30` | start no new job after 08:30 (running jobs finish) |
| `--only A1 A2 A4 A3` | run a subset |

Jobs start in the priority order of the plan: all Freeway (A1, A2, A4 for seeds 0–2, then A3), then
B1, B3, B2, B4. A3 waits for A1 of the same seed; B4 waits for B3 of the same seed (it reuses B3's
Carnival source).

## 4. While it runs

```bash
cat atari/results/overnight/job_status.csv           # pending / running / done / failed, attempts
tail -n 30 atari/logs/overnight/jobs/A1_seed0.txt    # one job's output
tail -n 3 atari/logs/overnight/hardware_usage.csv    # CPU %, RAM, GPU util / memory (every minute)
tensorboard --logdir atari/logs/overnight            # live training curves
```

To stop: `kill <pid of atari.overnight>` (or Ctrl-C if it runs in the foreground). Running jobs are
terminated and continue from their last checkpoint next time.

## 5. Crashes and resuming

- Every job is its own process; a crashed job is retried twice, resuming from its last checkpoint.
- Checkpoints every `ckpt_freq` steps (50k) keep the model, optimiser, step counter **and the replay
  buffer**, so a resumed run continues exactly: the exploration schedule continues from the saved step
  and there is no new random warm-up. Only the last 3 checkpoints are kept; the buffer file is
  deleted when a run finishes.
- Re-running the **same command** continues everything: finished runs are skipped, unfinished ones
  resume. Keep the same `--budget` and `--scale`.
- Each resume is recorded in `run_info.json` (sessions, start/end step, buffer restored, wall time).
  The first session's training-game log is kept (`monitor/`), the resumed one goes to `monitor_from_<step>/`.
  Evaluation points recorded after the last checkpoint of a killed session are moved to
  `<run>.discarded_after_<step>.csv` and recomputed.

## 6. Results

At the end `overnight.py` runs `python -m atari.plot_results --tag overnight` (you can run it any
time, also while jobs are still running). In `atari/results/overnight/`:

| File | Content |
|---|---|
| `overnight_summary.md` | the report: run status (completed / incomplete with steps reached / not started), resumes, Freeway and Demon Attack results with 95% CIs, paired transfer gains, hardware use and runtime |
| `run_status.csv` | per run: status, steps reached vs planned, sessions, resumes, wall time, device |
| `all_final_evaluations.csv`, `learning_curves.csv`, `training_games.csv` | every evaluation and training game |
| `freeway_summary.csv`, `freeway_comparisons.csv` | Freeway means/CIs; paired differences A2−A3, A2−A4, A4−A3 (hard), A2−A1, A4−A1 (easy) |
| `shooters_summary.csv`, `shooters_transfer_gains.csv` | Demon Attack zero-shot / final / curve area, and gains over B1 paired by seed |
| `hardware_summary.csv`, `job_status.csv`, `run_plan.json`, `workstation_check.json` | hardware use, job attempts, the exact plan and budget |
| `figures/*.png` | learning curves, training scores, Freeway comparison, Demon Attack before/after, transfer gain |

Only runs with a final model **and** a final evaluation count as completed in the result tables.
