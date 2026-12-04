"""Run the Atari experiments with Stable-Baselines3 DQN (CnnPolicy).

    Freeway (difficulty generalisation)
      A1  train on the easy configuration; evaluate on easy and hard
      A2  fixed progression easy -> medium -> hard (equal thirds of the budget)
      A3  zero-shot: the A1 model evaluated on hard, no extra training
      A4  train on the hard configuration from scratch (same budget as A1/A2)
    Shooters (cross-game transfer, target = Demon Attack)
      SRC_AIRRAID / SRC_CARNIVAL  source agents (needed by B2-B4)
      B1  Demon Attack from scratch
      B2  Air Raid -> Demon Attack   (full weight transfer, then fine-tune)
      B3  Carnival -> Demon Attack
      B4  Carnival -> Air Raid -> Demon Attack (sequential transfer)

Examples (from the CartPole_Transfer_Learning folder):
    python -m atari.train --exp A1 --seed 0 --budget test      # 1-minute smoke test
    python -m atari.train --exp freeway --seeds 0 1 2 --budget short
    python -m atari.train --exp shooters --seeds 0 --budget short
    python -m atari.train --exp all --seeds 0 1 2 --budget gpu
    python -m atari.train --exp A4 --seeds 0 --budget overnight --tag overnight   # separate output folders

Each run writes:
    atari/checkpoints/<run>/final.zip, ckpt_<steps>_steps.zip   models
    atari/logs/<run>/                                          TensorBoard + Monitor CSV
    atari/results/curves/<run>.csv                             evaluation learning curve
    atari/results/final/<run>.csv                              zero-shot / final evaluations
With --tag <name> these folders become atari/<folder>/<name>/ (pilot outputs untouched).
Finished runs are skipped; an interrupted run restarts from its latest checkpoint. Budgets
with save_buffer=True also restore the replay buffer, so the run continues exactly where
it stopped (same exploration rate, no extra warm-up); otherwise the buffer refills first.
"""
import argparse
import gc
import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from atari import configs as C
from atari.envs import make_env, set_flavour
from atari.evaluate import evaluate_model
from atari.hardware import hardware_info
from atari.transfer import transfer_weights


# --------------------------------------------------------------------------------------
# Callbacks
# --------------------------------------------------------------------------------------
class EvalCurveCallback(BaseCallback):
    """Evaluate on one or more configurations every `eval_freq` steps (and at step 0)
    and append the results to results/curves/<run>.csv."""

    def __init__(self, run: str, eval_cfgs: list, eval_freq: int, n_episodes: int, seed: int, t_start: float):
        super().__init__()
        self.run, self.eval_cfgs, self.eval_freq = run, eval_cfgs, eval_freq
        self.n_episodes, self.seed, self.t_start = n_episodes, seed, t_start
        self.path = C.RESULTS_DIR / "curves" / f"{run}.csv"
        self.rows = pd.read_csv(self.path).to_dict("records") if self.path.exists() else []
        self.next_eval = 0

    def _evaluate(self) -> None:
        step = self.num_timesteps
        if any(r["step"] == step for r in self.rows):
            return
        for cfg in self.eval_cfgs:
            res = evaluate_model(self.model, cfg, self.n_episodes, self.seed)
            self.rows.append({"run": self.run, "step": step, **res, "wall_time_s": time.time() - self.t_start})
            key = cfg["name"].split(" (")[0].replace(" ", "_")
            self.logger.record(f"eval/{key}_mean_score", res["mean_score"])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.rows).to_csv(self.path, index=False)
        print(f"  [{self.run}] step {step:>8,}: " + ", ".join(
            f"{r['eval_config']} {r['mean_score']:.1f}" for r in self.rows if r["step"] == step))

    def _on_training_start(self) -> None:
        stale = [r for r in self.rows if r["step"] > self.num_timesteps]
        if stale:   # evaluated after the checkpoint we resumed from: that trajectory was lost
            self.rows = [r for r in self.rows if r["step"] <= self.num_timesteps]
            pd.DataFrame(stale).to_csv(self.path.with_name(f"{self.run}.discarded_after_{self.num_timesteps}.csv"), index=False)
            print(f"  [{self.run}] dropped {len(stale)} curve rows recorded after the resume point")
        self.next_eval = (self.num_timesteps // self.eval_freq) * self.eval_freq
        if self.num_timesteps == 0:
            self._evaluate()                                  # step 0 = zero-shot / initial score
        self.next_eval += self.eval_freq

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self._evaluate()
            self.next_eval += self.eval_freq
        return True


class StageSwitchCallback(BaseCallback):
    """A2: change the Freeway configuration at fixed step boundaries. The new
    configuration applies from the next game (episode) on."""

    def __init__(self, stages: list, boundaries: list, run: str):
        super().__init__()
        self.stages, self.boundaries, self.run = stages, boundaries, run
        self.current = 0

    def _apply(self, idx: int) -> None:
        cfg = self.stages[idx]
        set_flavour(self.training_env, cfg["mode"], cfg["difficulty"])
        self.current = idx
        print(f"  [{self.run}] step {self.num_timesteps:>8,}: training configuration -> {cfg['name']}")

    def _on_training_start(self) -> None:
        idx = sum(self.num_timesteps >= b for b in self.boundaries)   # correct stage when resuming
        if idx > 0:
            self._apply(idx)

    def _on_step(self) -> bool:
        idx = sum(self.num_timesteps >= b for b in self.boundaries)
        if idx != self.current:
            self._apply(idx)
        return True


class ProgressCheckpointCallback(BaseCallback):
    """Every `freq` steps (by step count, so it lines up after a resume): save the model,
    optionally the replay buffer (one file, overwritten), and the run's progress."""

    def __init__(self, run: str, freq: int, info: dict, save_buffer: bool, keep: int | None):
        super().__init__()
        self.run, self.freq, self.info, self.save_buffer, self.keep = run, freq, info, save_buffer, keep
        self.dir = C.CHECKPOINT_DIR / run

    def _on_step(self) -> bool:
        n = self.num_timesteps
        if n % self.freq:
            return True
        self.dir.mkdir(parents=True, exist_ok=True)
        self.model.save(self.dir / f"ckpt_{n}_steps.zip")
        if self.save_buffer:
            # Written under a temporary name and renamed when complete; the previous buffer is
            # deleted only after that, so a kill at any moment leaves one complete, matching pair.
            tmp = self.dir / "replay_buffer.tmp.pkl"
            self.model.save_replay_buffer(tmp)
            tmp.replace(self.dir / f"replay_buffer_{n}.pkl")
            for old in buffer_files(self.run):
                if buffer_step(old) != n:
                    old.unlink()
        if self.keep:
            for old in ckpt_files(self.run)[:-self.keep]:
                if not (self.dir / f"replay_buffer_{old.stem.split('_')[1]}.pkl").exists():
                    old.unlink()
        self.info["steps_completed"] = n
        self.info["sessions"][-1].update(end_step=n, last_update=datetime.now().isoformat(timespec="seconds"))
        write_info(self.run, self.info)
        return True


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def new_model(cfg: dict, seed: int, run: str, log: bool = True, monitor_name: str = "monitor") -> DQN:
    """A fresh SB3 DQN on the training env of `cfg`. The initial weights depend only on
    `seed`, so a probe model built with log=False is identical to the run's model at step 0."""
    monitor_dir = None
    if log:
        (C.LOG_DIR / run).mkdir(parents=True, exist_ok=True)
        monitor_dir = str(C.LOG_DIR / run / monitor_name)
    env = make_env(cfg, seed=seed, training=True, monitor_dir=monitor_dir)
    return DQN("CnnPolicy", env, seed=seed, tensorboard_log=str(C.LOG_DIR) if log else None, verbose=0,
               device="auto", **C.DQN_KWARGS)


def final_path(run: str) -> Path:
    return C.CHECKPOINT_DIR / run / "final.zip"


def ckpt_files(run: str) -> list:
    return sorted((C.CHECKPOINT_DIR / run).glob("ckpt_*_steps.zip"), key=lambda p: int(p.stem.split("_")[1]))


def buffer_files(run: str) -> list:
    return list((C.CHECKPOINT_DIR / run).glob("replay_buffer_*.pkl"))


def buffer_step(path) -> int:
    return int(path.stem.rsplit("_", 1)[1])


def resume_point(run: str):
    """(checkpoint, replay-buffer file or None). Prefers the newest checkpoint that has a complete
    replay buffer saved at the same step, so the run continues exactly; otherwise the newest checkpoint."""
    ckpts = ckpt_files(run)
    if not ckpts:
        return None, None
    by_step = {int(c.stem.split("_")[1]): c for c in ckpts}
    with_buffer = sorted((buffer_step(b), b) for b in buffer_files(run) if buffer_step(b) in by_step)
    if with_buffer:
        step, buf = with_buffer[-1]
        return by_step[step], buf
    return ckpts[-1], None


def latest_checkpoint(run: str):
    ckpts = ckpt_files(run)
    return ckpts[-1] if ckpts else None


def write_info(run: str, info: dict) -> None:
    path = C.CHECKPOINT_DIR / run / "run_info.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=2, default=str))
    tmp.replace(path)


def write_final(run: str, rows: list) -> None:
    path = C.RESULTS_DIR / "final" / f"{run}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def load_source(init_from, seed: int) -> DQN:
    """Load a finished source model together with an env of ITS OWN game, so the
    transfer check compares the source game's actions with the target game's."""
    path, cfg = init_from
    return DQN.load(path, env=make_env(cfg, seed=seed, training=False), device="auto")


def train_run(run: str, exp: str, seed: int, train_cfg: dict, steps: int, eval_cfgs: list, budget: dict,
              init_from: tuple | None = None, stages: list | None = None) -> DQN:
    """Train one model for `steps` steps (skipped if already finished) and save it.

    init_from: (path, game config) of a finished source model whose weights are transferred first.
    stages:    A2 only; list of configs switched at equal intervals.
    """
    if final_path(run).exists():
        print(f"[{run}] already finished - skipping")
        return DQN.load(final_path(run), device="auto")

    t0 = time.time()
    resume, buf = resume_point(run)
    env_cfg = train_cfg
    if resume is not None and stages:   # A2 resumed: the first game after the resume already uses the right stage
        done = int(resume.stem.split("_")[1])
        env_cfg = stages[sum(done >= steps * k // len(stages) for k in range(1, len(stages)))]
    # A resumed session logs its training games separately, so the first session's log is kept.
    model = new_model(env_cfg, seed, run,
                      monitor_name=f"monitor_from_{resume.stem.split('_')[1]}" if resume else "monitor")
    info = train_info(run) if resume is not None else {}
    info.update({"run": run, "experiment": exp, "seed": seed, "status": "running", "train_config": train_cfg,
                 "eval_configs": [c["name"] for c in eval_cfgs], "steps": steps, "budget": budget,
                 "eval_epsilon": C.EVAL_EPSILON, "eval_max_frames": C.EVAL_MAX_FRAMES, "output_tag": C.OUTPUT_TAG, "device": str(model.device),
                 "dqn_kwargs": {k: str(v) for k, v in C.DQN_KWARGS.items()}, "hardware": hardware_info()})
    info.setdefault("sessions", [])
    for s in info["sessions"]:          # a session that never finished was killed or crashed
        if "wall_time_s" not in s:
            last = s.get("last_update", s["start"])
            s.update(interrupted=True, wall_time_s=(datetime.fromisoformat(last) - datetime.fromisoformat(s["start"])).total_seconds())
    session ={"start": datetime.now().isoformat(timespec="seconds"), "start_step": 0}

    if resume is not None:
        step = int(resume.stem.split("_")[1])
        model.set_parameters(str(resume), exact_match=True)       # weights + optimiser state
        model.num_timesteps = step
        if buf is not None:
            model.load_replay_buffer(buf)                            # continue exactly where we stopped
            session["buffer_restored"] = True
        else:
            # No matching buffer: refill it with random actions before learning continues.
            model.learning_starts = step + C.DQN_KWARGS["learning_starts"]
            session["buffer_restored"] = False
        session.update(start_step=step, resumed_from=resume.name)
        info["resumed_from"] = resume.name
        print(f"[{run}] resuming from {resume.name} (replay buffer restored: {session['buffer_restored']})")
    elif init_from is not None:
        info["transfer"] = transfer_weights(load_source(init_from, seed), model)
        info["transfer"]["source_model"] = str(init_from[0])
    info["sessions"].append(session)
    write_info(run, info)

    cbs = [EvalCurveCallback(run, eval_cfgs, budget["eval_freq"], budget["eval_episodes"], seed, t0),
           ProgressCheckpointCallback(run, budget["ckpt_freq"], info, budget.get("save_buffer", False),
                                      budget.get("keep_checkpoints"))]
    if stages:
        cbs.append(StageSwitchCallback(stages, [steps * k // len(stages) for k in range(1, len(stages))], run))
        info["stages"] = [s["name"] for s in stages]

    print(f"[{run}] training on {train_cfg['name']} for {steps:,} steps ({model.device}), "
          f"exploration rate now {model.exploration_schedule(1 - model.num_timesteps / steps):.3f}")
    remaining = steps - model.num_timesteps
    model.learn(total_timesteps=remaining, callback=cbs, reset_num_timesteps=resume is None,
                tb_log_name=run, log_interval=10)
    model.save(final_path(run))
    model.replay_buffer = None      # free ~1.4 GB now: evaluation only needs the network
    gc.collect()
    session.update(end=datetime.now().isoformat(timespec="seconds"), end_step=model.num_timesteps,
                   wall_time_s=time.time() - t0)
    info["wall_time_s"] = sum(s.get("wall_time_s", 0.0) for s in info["sessions"])
    info.update(status="completed", steps_completed=model.num_timesteps)
    write_info(run, info)
    if budget.get("save_buffer"):    # the finished model is saved; free disk space
        for f in buffer_files(run) + [C.CHECKPOINT_DIR / run / "replay_buffer.tmp.pkl"]:
            f.unlink(missing_ok=True)
    print(f"[{run}] done in {info['wall_time_s'] / 60:.1f} min")
    return model


def final_rows(run: str, exp: str, seed: int, model, cfgs: list, budget: dict, phase: str) -> list:
    rows = []
    for cfg in cfgs:
        res = evaluate_model(model, cfg, budget["final_episodes"], seed)
        rows.append({"run": run, "experiment": exp, "seed": seed, "phase": phase, **res})
        print(f"  [{run}] {phase} on {cfg['name']}: {res['mean_score']:.1f} ± {res['std_score']:.1f}")
    return rows


def train_info(run: str) -> dict:
    p = C.CHECKPOINT_DIR / run / "run_info.json"
    return json.loads(p.read_text()) if p.exists() else {}


def already_evaluated(run: str) -> bool:
    """Finished model AND its final evaluation file exist: nothing left to do."""
    f = C.RESULTS_DIR / "final" / f"{run}.csv"
    return final_path(run).exists() and f.exists() and (pd.read_csv(f)["phase"] != "zero_shot").any()


# --------------------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------------------
def exp_A1(seed, budget):
    run = f"A1_seed{seed}"
    if already_evaluated(run):
        return print(f"[{run}] already evaluated - skipping")
    model = train_run(run, "A1", seed, C.FREEWAY_EASY, budget["freeway"], [C.FREEWAY_EASY, C.FREEWAY_HARD], budget)
    rows = final_rows(run, "A1", seed, model, [C.FREEWAY_EASY], budget, "final")
    info = train_info(run)
    for r in rows:
        r.update(train_steps=budget["freeway"], train_time_s=info.get("wall_time_s"))
    write_final(run, rows)


def exp_A3(seed, budget):
    """Zero-shot: the A1 model on the hard configuration, no further training."""
    src = final_path(f"A1_seed{seed}")
    if (C.RESULTS_DIR / "final" / f"A3_seed{seed}.csv").exists():
        return print(f"[A3_seed{seed}] already evaluated - skipping")
    if not src.exists():
        exp_A1(seed, budget)
    model = DQN.load(src, device="auto")
    rows = final_rows(f"A3_seed{seed}", "A3", seed, model, [C.FREEWAY_HARD], budget, "zero_shot")
    for r in rows:
        r.update(train_steps=0, train_time_s=0.0, source_run=f"A1_seed{seed}")
    write_final(f"A3_seed{seed}", rows)


def exp_A2(seed, budget):
    run = f"A2_seed{seed}"
    if already_evaluated(run):
        return print(f"[{run}] already evaluated - skipping")
    model = train_run(run, "A2", seed, C.FREEWAY_EASY, budget["freeway"], [C.FREEWAY_EASY, C.FREEWAY_HARD],
                      budget, stages=C.FREEWAY_STAGES)
    rows = final_rows(run, "A2", seed, model, [C.FREEWAY_HARD, C.FREEWAY_EASY], budget, "final")
    info = train_info(run)
    for r in rows:
        r.update(train_steps=budget["freeway"], train_time_s=info.get("wall_time_s"))
    write_final(run, rows)


def exp_A4(seed, budget):
    """Hard configuration from scratch, same budget as A1/A2: can it be learned without a curriculum?"""
    run = f"A4_seed{seed}"
    if already_evaluated(run):
        return print(f"[{run}] already evaluated - skipping")
    model = train_run(run, "A4", seed, C.FREEWAY_HARD, budget["freeway"], [C.FREEWAY_EASY, C.FREEWAY_HARD], budget)
    rows = final_rows(run, "A4", seed, model, [C.FREEWAY_HARD, C.FREEWAY_EASY], budget, "final")
    info = train_info(run)
    for r in rows:
        r.update(train_steps=budget["freeway"], train_time_s=info.get("wall_time_s"))
    write_final(run, rows)


def exp_source(game_cfg, tag, seed, budget):
    run = f"SRC_{tag}_seed{seed}"
    train_run(run, f"SRC_{tag}", seed, game_cfg, budget["source"], [game_cfg], budget)
    return final_path(run), game_cfg


def exp_target(exp, seed, budget, init_from=None):
    """Train on Demon Attack (from scratch or from transferred weights) and evaluate."""
    run = f"{exp}_seed{seed}"
    if already_evaluated(run):
        return print(f"[{run}] already evaluated - skipping")
    rows = []
    if not final_path(run).exists():
        # Score before any Demon Attack training: the transferred network, or for
        # scratch (B1) the untrained network. Same protocol as the final evaluation.
        probe = new_model(C.DEMON_ATTACK, seed, run, log=False)
        if init_from is not None:
            transfer_weights(load_source(init_from, seed), probe, verbose=False)
        rows += final_rows(run, exp, seed, probe, [C.DEMON_ATTACK], budget, "zero_shot")
        del probe
    model = train_run(run, exp, seed, C.DEMON_ATTACK, budget["target"], [C.DEMON_ATTACK], budget, init_from=init_from)
    rows += final_rows(run, exp, seed, model, [C.DEMON_ATTACK], budget, "final")
    info = train_info(run)
    for r in rows:
        r.update(train_steps=0 if r["phase"] == "zero_shot" else budget["target"],
                 train_time_s=info.get("wall_time_s") if r["phase"] == "final" else 0.0,
                 source_model=str(init_from[0]) if init_from else "")
    old = C.RESULTS_DIR / "final" / f"{run}.csv"
    if old.exists() and not any(r["phase"] == "zero_shot" for r in rows):
        rows = pd.read_csv(old).query("phase == 'zero_shot'").to_dict("records") + rows
    write_final(run, rows)


def exp_B1(seed, budget):
    exp_target("B1", seed, budget)


def exp_B2(seed, budget):
    exp_target("B2", seed, budget, init_from=exp_source(C.AIR_RAID, "AIRRAID", seed, budget))


def exp_B3(seed, budget):
    exp_target("B3", seed, budget, init_from=exp_source(C.CARNIVAL, "CARNIVAL", seed, budget))


def exp_B4(seed, budget):
    carnival = exp_source(C.CARNIVAL, "CARNIVAL", seed, budget)            # same source as B3
    mid = f"B4_AIRRAID_seed{seed}"                                         # Carnival -> Air Raid
    train_run(mid, "B4_AIRRAID", seed, C.AIR_RAID, budget["source"], [C.AIR_RAID], budget, init_from=carnival)
    exp_target("B4", seed, budget, init_from=(final_path(mid), C.AIR_RAID))  # -> Demon Attack


EXPERIMENTS = {"A1": exp_A1, "A2": exp_A2, "A3": exp_A3, "A4": exp_A4,
               "B1": exp_B1, "B2": exp_B2, "B3": exp_B3, "B4": exp_B4}
GROUPS = {"freeway": ["A1", "A3", "A2", "A4"], "shooters": ["B1", "B2", "B3", "B4"]}
GROUPS["all"] = GROUPS["freeway"] + GROUPS["shooters"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Atari transfer experiments (SB3 DQN)")
    p.add_argument("--exp", required=True, help="A1 A2 A3 A4 B1 B2 B3 B4, or a group: freeway | shooters | all")
    p.add_argument("--seeds", "--seed", type=int, nargs="+", default=[0])
    p.add_argument("--budget", default="short", choices=list(C.BUDGETS))
    p.add_argument("--steps", type=int, help="override every training budget (agent steps)")
    p.add_argument("--threads", type=int, default=1, help="torch CPU threads per process")
    p.add_argument("--tag", default="", help="output sub-folder, e.g. overnight (keeps pilot outputs untouched)")
    p.add_argument("--scale", type=float, default=1.0,
                   help="multiply the budget's training steps, eval_freq and ckpt_freq (keep it the same when resuming)")
    a = p.parse_args()

    torch.set_num_threads(a.threads)
    C.set_output_tag(a.tag)
    budget = dict(C.BUDGETS[a.budget], name=a.budget)
    budget.setdefault("final_episodes", max(5, budget["eval_episodes"]))
    C.EVAL_EPSILON = budget.get("eval_epsilon", C.EVAL_EPSILON)
    C.EVAL_MAX_FRAMES = budget.get("eval_max_frames", C.EVAL_MAX_FRAMES)
    if a.scale != 1.0:      # same number of evaluation points, proportionally fewer steps
        for k in ("freeway", "source", "target", "eval_freq", "ckpt_freq"):
            budget[k] = max(1_000, int(round(budget[k] * a.scale / 1_000)) * 1_000)
        budget["freeway"] = max(3_000, budget["freeway"] // 3_000 * 3_000)   # A2: equal thirds
        budget.update(name=f"{a.budget} x{a.scale:g}", scale=a.scale)
    if a.steps:
        budget.update(freeway=a.steps, source=a.steps, target=a.steps)
    names = GROUPS.get(a.exp, [a.exp])
    for seed in a.seeds:
        for name in names:
            EXPERIMENTS[name](seed, budget)
