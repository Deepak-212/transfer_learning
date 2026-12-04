"""Run the experiment phases. Every phase is resumable: finished runs are skipped.

    Phase 0  source      train the nominal source DQN for every seed
    Phase 1  zeroshot    evaluate each source (and a random network) on a sweep of
                         single-parameter changes and on every preset target, no training
    Phase 2  transfer    fine-tune every (target, strategy, seed) for the target budget
    Phase 3  curriculum  multi-task source training with different orderings, then full
                         transfer to the curriculum targets (+ scratch/full baselines)

Usage (from the project root):
    python -m experiments.run_experiments --preset smoke --phase all
    python -m experiments.run_experiments --preset quick --phase all --workers 2
    python -m experiments.run_experiments --preset standard --phase transfer --workers 2
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import pandas as pd

from agents.dqn import DQNAgent
from environments.parametric_cartpole import NOMINAL_PARAMS, PARAM_NAMES
from experiments.environment_configs import ExperimentPreset, get_preset, make_spec, spec_from_name, spec_table
from training.evaluate import eval_seed_for, evaluate_policy
from training.loop import configure_torch
from training.train_source import train_source
from transfer.curriculum import curriculum_tasks, make_task_sampler
from transfer.finetuning import finetune


# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
def source_ckpt_path(root: Path, seed: int) -> Path:
    return Path(root) / "checkpoints" / "source" / f"nominal_seed{seed}.pt"


def target_ckpt_path(root: Path, rid: str) -> Path:
    return Path(root) / "checkpoints" / "target" / f"{rid}.pt"


def curriculum_ckpt_path(root: Path, target: str, ordering: str, seed: int) -> Path:
    return Path(root) / "checkpoints" / "curriculum" / f"{target}__{ordering}__seed{seed}.pt"


def runs_dir(root: Path) -> Path:
    return Path(root) / "results" / "runs"


def run_id(target: str, strategy: str, seed: int) -> str:
    return f"{target}__{strategy}__seed{seed}"


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def _parallel_map(fn, jobs: list, workers: int):
    """Yield fn(job) for every job, in completion order (sequential if workers <= 1).

    Linux (incl. Colab) uses "fork", so functions defined in a notebook work in workers.
    Windows and macOS use "spawn", which can only run functions importable from the
    package: run from the command line there, or the notebook falls back to sequential.
    """
    use_fork = sys.platform.startswith("linux")
    if workers > 1 and not use_fork and getattr(fn, "__module__", "") == "__main__":
        print("[parallel] Notebook-defined functions cannot be sent to worker processes on this OS; "
              "running sequentially. Use `python -m experiments.run_experiments --workers N` for parallel runs.")
        workers = 1
    if workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            yield fn(job)
        return
    ctx = mp.get_context("fork" if use_fork else "spawn")
    with ctx.Pool(processes=workers, initializer=configure_torch, initargs=(1,)) as pool:
        yield from pool.imap_unordered(fn, jobs)


# --------------------------------------------------------------------------------------
# Phase 0: source training
# --------------------------------------------------------------------------------------
def _source_job(job: dict) -> dict:
    preset: ExperimentPreset = job["preset"]
    path = Path(job["path"])
    if path.exists() and not job["force"]:
        meta = DQNAgent.load_checkpoint(path)["extra"]
        return {"seed": job["seed"], "status": "skipped", **{k: meta.get(k) for k in ("best_eval", "best_step", "final_eval")}}
    _, res = train_source(NOMINAL_PARAMS, seed=job["seed"], total_steps=preset.source_steps, config=preset.dqn,
                          eval_every=preset.source_eval_every, eval_episodes=preset.source_eval_episodes,
                          checkpoint_path=path, save_buffer=True)
    return {"seed": job["seed"], "status": "trained", "best_eval": res.best_eval, "best_step": res.best_step,
            "final_eval": float(res.curve["eval_return"].iloc[-1]), "wall_time_s": res.wall_time_s}


def run_source_phase(preset: ExperimentPreset, root: Path = Path("."), workers: int = 1, force: bool = False) -> pd.DataFrame:
    jobs = [{"preset": preset, "seed": s, "path": str(source_ckpt_path(root, s)), "force": force} for s in preset.seeds]
    rows = []
    for out in _parallel_map(_source_job, jobs, workers):
        rows.append(out)
        print(f"[source] seed {out['seed']}: {out['status']} | best eval {out['best_eval']:.1f} at step {out['best_step']}")
    df = pd.DataFrame(rows).sort_values("seed")
    _write_csv(df, Path(root) / "results" / "source_summary.csv")
    return df


# --------------------------------------------------------------------------------------
# Phase 1: zero-shot sweep
# --------------------------------------------------------------------------------------
def _zeroshot_job(job: dict) -> list[dict]:
    preset: ExperimentPreset = job["preset"]
    seed = job["seed"]
    agents = {"source": DQNAgent.from_checkpoint(job["path"]),
              "random_init": DQNAgent(4, 2, preset.dqn, seed)}
    specs = [make_spec()] + [make_spec(**{p: s}) for p in PARAM_NAMES for s in preset.zero_shot_scales if s != 1.0]
    specs += [s for s in preset.all_target_specs() if s.name not in {x.name for x in specs}]
    rows = []
    for spec in specs:
        info = spec.row()
        sweep_param = info["varied"] if info["n_varied"] == 1 else ("nominal" if info["n_varied"] == 0 else "multi")
        for init, agent in agents.items():
            ev = evaluate_policy(agent, spec.params, n_episodes=preset.zero_shot_episodes, seed=eval_seed_for(seed))
            rows.append({"seed": seed, "init": init, "sweep_param": sweep_param,
                         "scale": info[f"scale_{sweep_param}"] if sweep_param in PARAM_NAMES else 1.0,
                         **info, "mean_return": ev["mean_return"], "std_return": ev["std_return"],
                         "success_rate": ev["success_rate"]})
    return rows


def run_zeroshot_phase(preset: ExperimentPreset, root: Path = Path("."), workers: int = 1) -> pd.DataFrame:
    jobs = []
    for s in preset.seeds:
        path = source_ckpt_path(root, s)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing - run the source phase first")
        jobs.append({"preset": preset, "seed": s, "path": str(path)})
    rows = []
    for out in _parallel_map(_zeroshot_job, jobs, workers):
        rows.extend(out)
        print(f"[zeroshot] seed {out[0]['seed']}: {len(out)} evaluations")
    df = pd.DataFrame(rows).sort_values(["seed", "init", "sweep_param", "scale"]).reset_index(drop=True)
    _write_csv(df, Path(root) / "results" / "zeroshot.csv")
    return df


# --------------------------------------------------------------------------------------
# Phase 2: transfer + budgeted fine-tuning
# --------------------------------------------------------------------------------------
def _finetune_job(job: dict) -> dict:
    out_path = Path(job["out"])
    if out_path.exists() and not job["force"]:
        return {"run_id": job["run_id"], "status": "skipped"}
    preset: ExperimentPreset = job["preset"]
    spec = spec_from_name(job["target"])
    ckpt = target_ckpt_path(Path(job["root"]), job["run_id"]) if preset.save_target_checkpoints else None
    res = finetune(job["strategy"], job["source"], spec.params, preset.target_budget, job["seed"],
                   config=preset.dqn, eval_every=preset.eval_every, eval_episodes=preset.eval_episodes,
                   checkpoint_path=ckpt)
    curve = res.curve.drop(columns=["strategy"])
    curve.insert(0, "run_id", job["run_id"])
    curve.insert(1, "phase", job["phase"])
    curve.insert(2, "target", job["target"])
    curve.insert(3, "strategy", job["label"])
    curve.insert(4, "seed", job["seed"])
    curve.insert(5, "budget", preset.target_budget)
    curve["wall_time_s"] = res.wall_time_s
    _write_csv(curve, out_path)
    return {"run_id": job["run_id"], "status": "trained", "final": float(curve["eval_return"].iloc[-1]),
            "wall_time_s": res.wall_time_s}


def _transfer_jobs(preset: ExperimentPreset, root: Path, targets, strategies, force: bool, phase: str) -> list[dict]:
    jobs = []
    for target in targets:
        for strategy in strategies:
            for seed in preset.seeds:
                rid = run_id(target, strategy, seed)
                jobs.append({"preset": preset, "phase": phase, "target": target, "strategy": strategy,
                             "label": strategy, "seed": seed, "run_id": rid, "root": str(root),
                             "source": None if strategy == "scratch" else str(source_ckpt_path(root, seed)),
                             "out": str(runs_dir(root) / f"{rid}.csv"), "force": force})
    return jobs


def _run_jobs(jobs: list[dict], fn, workers: int, tag: str) -> list[dict]:
    todo = [j for j in jobs if j.get("force") or not Path(j["out"]).exists()]
    print(f"[{tag}] {len(jobs)} runs, {len(jobs) - len(todo)} already done, {len(todo)} to run")
    results, t0 = [], time.time()
    for i, out in enumerate(_parallel_map(fn, todo, workers), 1):
        results.append(out)
        print(f"[{tag}] {i}/{len(todo)} {out['run_id']}: final eval {out.get('final', float('nan')):.1f} "
              f"({out.get('wall_time_s', 0):.0f}s, elapsed {(time.time() - t0) / 60:.1f} min)")
    return results


def run_transfer_phase(preset: ExperimentPreset, root: Path = Path("."), workers: int = 1, force: bool = False) -> list[dict]:
    for s in preset.seeds:
        if not source_ckpt_path(root, s).exists():
            raise FileNotFoundError(f"{source_ckpt_path(root, s)} missing - run the source phase first")
    _write_csv(spec_table(preset.all_target_specs()), Path(root) / "results" / "targets.csv")
    jobs = _transfer_jobs(preset, root, preset.targets, preset.strategies, force, phase="transfer")
    return _run_jobs(jobs, _finetune_job, workers, "transfer")


# --------------------------------------------------------------------------------------
# Phase 3: curriculum
# --------------------------------------------------------------------------------------
def _curriculum_job(job: dict) -> dict:
    out_path = Path(job["out"])
    if out_path.exists() and not job["force"]:
        return {"run_id": job["run_id"], "status": "skipped"}
    preset: ExperimentPreset = job["preset"]
    spec = spec_from_name(job["target"])
    seed, ordering = job["seed"], job["ordering"]
    ckpt = Path(job["ckpt"])
    if not ckpt.exists() or job["force"]:
        tasks = curriculum_tasks(spec.params, preset.curriculum_n_tasks)
        sampler = make_task_sampler(ordering, tasks, preset.source_steps, seed=seed)
        _, src_res = train_source(NOMINAL_PARAMS, seed=seed, total_steps=preset.source_steps, config=preset.dqn,
                                  eval_every=preset.source_eval_every, eval_episodes=preset.source_eval_episodes,
                                  checkpoint_path=ckpt, save_buffer=False, task_sampler=sampler,
                                  extra_metadata={"curriculum": ordering, "tasks": [t.to_dict() for t in tasks],
                                                  "stage_history": getattr(sampler, "history", None)})
        src_res.episodes.assign(seed=seed, ordering=ordering, target=job["target"]).to_csv(
            ckpt.with_suffix(".episodes.csv"), index=False)
    job = {**job, "source": str(ckpt), "strategy": "full"}
    return _finetune_job(job)


def run_curriculum_phase(preset: ExperimentPreset, root: Path = Path("."), workers: int = 1, force: bool = False) -> list[dict]:
    if not preset.curriculum_targets:
        print("[curriculum] preset has no curriculum targets - skipping")
        return []
    _write_csv(spec_table(preset.all_target_specs()), Path(root) / "results" / "targets.csv")
    # Baselines on the curriculum targets: scratch and single-source full transfer.
    baseline_jobs = _transfer_jobs(preset, root, preset.curriculum_targets, ("scratch", "full"), force, phase="transfer")
    results = _run_jobs(baseline_jobs, _finetune_job, workers, "curriculum-baselines")
    jobs = []
    for target in preset.curriculum_targets:
        for ordering in preset.curriculum_orderings:
            for seed in preset.seeds:
                label = f"curriculum_{ordering}"
                rid = run_id(target, label, seed)
                jobs.append({"preset": preset, "phase": "curriculum", "target": target, "ordering": ordering,
                             "label": label, "seed": seed, "run_id": rid, "root": str(root),
                             "ckpt": str(curriculum_ckpt_path(root, target, ordering, seed)),
                             "out": str(runs_dir(root) / f"{rid}.csv"), "force": force})
    return results + _run_jobs(jobs, _curriculum_job, workers, "curriculum")


def run_all(preset: ExperimentPreset, root: Path = Path("."), workers: int = 1, force: bool = False) -> None:
    t0 = time.time()
    run_source_phase(preset, root, workers, force)
    run_zeroshot_phase(preset, root, workers)
    run_transfer_phase(preset, root, workers, force)
    run_curriculum_phase(preset, root, workers, force)
    print(f"All phases finished in {(time.time() - t0) / 60:.1f} min")


PHASES = {"source": run_source_phase, "zeroshot": run_zeroshot_phase, "transfer": run_transfer_phase,
          "curriculum": run_curriculum_phase, "all": run_all}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Transfer-DQN CartPole experiments")
    p.add_argument("--preset", default="quick", help="smoke | quick | standard | full")
    p.add_argument("--phase", default="all", choices=list(PHASES))
    p.add_argument("--workers", type=int, default=1, help="parallel processes (Colab CPU: 2)")
    p.add_argument("--root", default=".", help="project root containing checkpoints/ and results/")
    p.add_argument("--seeds", type=int, nargs="*", help="override the preset's seeds")
    p.add_argument("--force", action="store_true", help="re-run finished runs")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    configure_torch(1)
    preset = get_preset(args.preset)
    if args.seeds:
        preset = preset.updated(seeds=tuple(args.seeds))
    fn = PHASES[args.phase]
    if args.phase == "zeroshot":
        fn(preset, Path(args.root), args.workers)
    else:
        fn(preset, Path(args.root), args.workers, args.force)
