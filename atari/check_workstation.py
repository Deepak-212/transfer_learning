"""Check a machine before the overnight run, and estimate how long it will take.

    python -m atari.check_workstation                # everything, benchmarks 1 and 2 lanes
    python -m atari.check_workstation --hours 9      # recommend a budget that fits in 9 h
    python -m atari.check_workstation --lanes 1 2 3  # also benchmark 3 jobs at once

It prints (and saves to atari/results/overnight/workstation_check.json):
  1. hardware and library versions, CUDA, GPUs, free disk
  2. every game configuration builds, and the Freeway 'always UP' sanity check
  3. pilot and overnight runs that already exist
  4. measured DQN training speed and evaluation speed, for 1, 2, ... jobs at once
  5. runtime, memory and disk estimates for the 'overnight' and 'overnight_small' budgets
Nothing here trains a real model or touches existing results.
"""
import argparse
import json
import multiprocessing as mp
import shutil
import time

import numpy as np

from atari import configs as C
from atari.hardware import hardware_info, nvidia_smi
from atari.overnight import scaled_budget

# Agent steps per evaluation game (1 step = 4 frames). Freeway always lasts 2,048 steps. Demon
# Attack games often last until the cap (pilot: mean ~12k steps uncapped); the overnight budgets cap
# evaluation games at 18k frames = 4,500 steps, so 4,000 is assumed. Air Raid / Carnival: ~700 in the pilot.
EPISODE_STEPS = {"Freeway": 2_048, "DemonAttack": 4_000, "source": 1_000}
BUFFER_GB = 1.45          # 50k-transition replay buffer with optimize_memory_usage (in RAM and as .pkl on disk)
PROCESS_OVERHEAD_GB = 1.0  # python + torch + envs + evaluation env, per job
CKPT_MB = 27


def plan_runs(budget: dict, seeds=(0, 1, 2)) -> list:
    """(run, train_steps, number of evaluated configs, episode length) for every training run."""
    fw, src, tgt = budget["freeway"], budget["source"], budget["target"]
    runs = []
    for s in seeds:
        runs += [(f"A1_seed{s}", fw, 2, "Freeway"), (f"A2_seed{s}", fw, 2, "Freeway"), (f"A4_seed{s}", fw, 2, "Freeway"),
                 (f"B1_seed{s}", tgt, 1, "DemonAttack"), (f"SRC_CARNIVAL_seed{s}", src, 1, "source"),
                 (f"B3_seed{s}", tgt, 1, "DemonAttack"), (f"SRC_AIRRAID_seed{s}", src, 1, "source"),
                 (f"B2_seed{s}", tgt, 1, "DemonAttack"), (f"B4_AIRRAID_seed{s}", src, 1, "source"),
                 (f"B4_seed{s}", tgt, 1, "DemonAttack")]
    return runs


def eval_steps(budget: dict, steps: int, n_cfgs: int, kind: str) -> int:
    """Agent steps spent evaluating one run: learning-curve points + final/zero-shot evaluations."""
    points = steps // budget["eval_freq"] + 1
    finals = {"Freeway": 2, "DemonAttack": 2, "source": 0}[kind]   # Freeway: 2 configs; Demon Attack: zero-shot + final
    return EPISODE_STEPS[kind] * (points * n_cfgs * budget["eval_episodes"] + finals * budget["final_episodes"])


def _bench_worker(threads: int, train_steps: int, eval_steps_n: int, q):
    import numpy as np
    import torch
    from stable_baselines3 import DQN
    from atari.envs import make_env
    torch.set_num_threads(threads)
    kw = dict(C.DQN_KWARGS, buffer_size=20_000, learning_starts=1_000)
    model = DQN("CnnPolicy", make_env(C.FREEWAY_EASY, seed=0, training=True), seed=0, verbose=0, device="auto", **kw)
    model.learn(1_500)                                   # fill past learning_starts, warm up
    t = time.time()
    model.learn(train_steps, reset_num_timesteps=False)
    train_rate = train_steps / (time.time() - t)
    venv = make_env(C.FREEWAY_EASY, seed=C.EVAL_SEED_OFFSET, training=False)
    obs, t = venv.reset(), time.time()
    for _ in range(eval_steps_n):
        action, _ = model.predict(obs, deterministic=True)
        obs, *_ = venv.step(action)
    q.put({"train_steps_per_s": train_rate, "eval_steps_per_s": eval_steps_n / (time.time() - t), "device": str(model.device)})


def benchmark(lanes: int, threads: int, train_steps: int, eval_steps_n: int) -> dict:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_bench_worker, args=(threads, train_steps, eval_steps_n, q)) for _ in range(lanes)]
    t = time.time()
    for p in procs:
        p.start()
    res = [q.get() for _ in procs]
    for p in procs:
        p.join()
    return {"lanes": lanes, "threads_per_job": threads, "device": res[0]["device"],
            "train_steps_per_s_per_job": sum(r["train_steps_per_s"] for r in res) / lanes,
            "train_steps_per_s_total": sum(r["train_steps_per_s"] for r in res),
            "eval_steps_per_s_total": sum(r["eval_steps_per_s"] for r in res),
            "benchmark_wall_s": time.time() - t}


# Runs of each priority group, in the order overnight.py starts them.
PRIORITY = [("Freeway A1-A4", ("A1_", "A2_", "A4_")), ("B1", ("B1_",)), ("B3", ("SRC_CARNIVAL_", "B3_")),
            ("B2", ("SRC_AIRRAID_", "B2_")), ("B4", ("B4_AIRRAID_", "B4_"))]


def estimate(budget_name: str, bench: dict, scale: float = 1.0) -> dict:
    b = scaled_budget(budget_name, scale)
    runs = plan_runs(b)
    hours = lambda rs: sum(r[1] / bench["train_steps_per_s_total"] + eval_steps(b, r[1], r[2], r[3]) / bench["eval_steps_per_s_total"]
                           for r in rs) / 3600 * 1.1
    cumulative, total = {}, 0.0
    for name, prefixes in PRIORITY:
        total += hours([r for r in runs if r[0].startswith(prefixes)])
        cumulative[name] = total
    tr = sum(r[1] for r in runs)
    ev = sum(eval_steps(b, r[1], r[2], r[3]) for r in runs)
    return {"budget": budget_name, "scale": scale, "lanes": bench["lanes"], "train_steps_total": tr, "eval_steps_total": ev,
            "hours_all": total, "hours_freeway_only": cumulative["Freeway A1-A4"], "hours_cumulative_by_priority": cumulative,
            "ram_gb_needed": bench["lanes"] * (BUFFER_GB + PROCESS_OVERHEAD_GB) + 1.0,
            "disk_gb_needed": bench["lanes"] * BUFFER_GB + len(runs) * (b.get("keep_checkpoints", 3) + 1) * CKPT_MB / 1000 + 0.5}


def existing_runs() -> dict:
    out = {}
    for tag in ("", "overnight"):
        root = C.ATARI_DIR / "checkpoints" / tag
        if not root.exists():
            continue
        for d in sorted(p for p in root.iterdir() if p.is_dir() and "_seed" in p.name):
            info = json.loads((d / "run_info.json").read_text()) if (d / "run_info.json").exists() else {}
            ck = sorted(d.glob("ckpt_*_steps.zip"), key=lambda p: int(p.stem.split("_")[1]))
            out[f"{tag or 'pilot'}/{d.name}"] = {
                "final_model": (d / "final.zip").exists(),
                "status": info.get("status") or ("completed" if (d / "final.zip").exists() else "incomplete"),
                "steps": info.get("steps"), "latest_checkpoint": ck[-1].name if ck else None,
                "replay_buffer_saved": any(d.glob("replay_buffer_*.pkl"))}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lanes", type=int, nargs="+", default=[1, 2], help="numbers of simultaneous jobs to benchmark")
    p.add_argument("--threads", type=int, default=2, help="torch CPU threads per job (same as overnight.py)")
    p.add_argument("--hours", type=float, default=10.0, help="time available for the overnight run")
    p.add_argument("--bench-steps", type=int, default=3_000, help="training steps per benchmark")
    p.add_argument("--skip-env-check", action="store_true")
    a = p.parse_args()
    report = {}

    print("=" * 70 + "\n1. Hardware and software\n" + "=" * 70)
    hw = hardware_info()
    disk = shutil.disk_usage(C.ATARI_DIR)
    hw["disk_free_gb"] = round(disk.free / 1e9, 1)
    for k, v in hw.items():
        print(f"  {k:22s} {v}")
    smi = nvidia_smi()
    if smi:
        print("  nvidia-smi (name, total MB, used MB, util %, driver):")
        for row in smi:
            print("   ", row)
    if not hw["cuda_available"]:
        print("  -> No CUDA GPU visible to PyTorch: training will run on the CPU.")
        if hw.get("nvidia_smi_error"):
            print("     nvidia-smi is installed but cannot talk to the NVIDIA driver: the driver/kernel module is the\n"
                  "     problem, not PyTorch. Fix the driver (see OVERNIGHT.md), then run this check again.")
        elif smi:
            print("     nvidia-smi sees a GPU, so install the CUDA build of PyTorch (pytorch.org).")
    report["hardware"] = hw

    if not a.skip_env_check:
        print("\n" + "=" * 70 + "\n2. Environments\n" + "=" * 70)
        from atari.envs import always_up_score, describe
        for cfg in (C.FREEWAY_EASY, C.FREEWAY_MEDIUM, C.FREEWAY_HARD, C.AIR_RAID, C.CARNIVAL, C.DEMON_ATTACK):
            d = describe(cfg)
            print(f"  OK  {cfg['name']:24s} obs {d.get('obs_shape')}  actions {d.get('n_actions')}")
        report["always_up"] = {}
        for cfg, ref in ((C.FREEWAY_EASY, 21.2), (C.FREEWAY_MEDIUM, 6.6), (C.FREEWAY_HARD, 0.0)):
            s = always_up_score(cfg, seeds=(0, 1, 2))
            report["always_up"][cfg["name"]] = s
            print(f"  Freeway always-UP {cfg['name']:24s} {s:5.1f}  (expected about {ref})")

    print("\n" + "=" * 70 + "\n3. Existing runs (pilot outputs are never modified by the overnight run)\n" + "=" * 70)
    runs = existing_runs()
    for k, v in runs.items():
        print(f"  {k:32s} final={v['final_model']!s:5s} status={v['status']:10s} latest ckpt={v['latest_checkpoint']}")
    if not runs:
        print("  none")
    report["existing_runs"] = runs

    print("\n" + "=" * 70 + "\n4. Speed benchmark (Freeway, real DQN updates)\n" + "=" * 70)
    benches = []
    for lanes in a.lanes:
        b = benchmark(lanes, a.threads, a.bench_steps, 2_000)
        benches.append(b)
        print(f"  {lanes} job(s) at once on {b['device']}: {b['train_steps_per_s_per_job']:.0f} train steps/s per job, "
              f"{b['train_steps_per_s_total']:.0f} total; evaluation {b['eval_steps_per_s_total']:.0f} steps/s total")
    report["benchmarks"] = benches

    print("\n" + "=" * 70 + "\n5. Estimates for the full suite (Freeway A1/A2/A4 + shooters B1-B4, seeds 0-2)\n" + "=" * 70)
    print("  Approximate: +10% overhead; evaluation games assumed 2,048 steps (Freeway), 4,000 (Demon Attack, 5-min cap),\n"
          "  1,000 (Air Raid, Carnival); evaluation speed measured on Freeway. A3 only evaluates (included in A1's cost).")
    ests = [estimate(n, b) for n in ("overnight", "overnight_small") for b in benches]
    for e in ests:
        print(f"  {e['budget']:16s} {e['lanes']} lane(s): {e['hours_all']:5.1f} h total "
              f"(Freeway part {e['hours_freeway_only']:4.1f} h), {e['train_steps_total'] / 1e6:.1f}M train steps, "
              f"RAM ~{e['ram_gb_needed']:.0f} GB, disk ~{e['disk_gb_needed']:.0f} GB")
    report["estimates"] = ests
    for e in ests:
        print(f"    {e['budget']:16s} {e['lanes']} lane(s) cumulative h: "
              + ", ".join(f"{k} {h:.1f}" for k, h in e["hours_cumulative_by_priority"].items()))

    ram = hw.get("ram_available_gb") or 0
    fits = [e for e in ests if e["ram_gb_needed"] <= ram and e["disk_gb_needed"] <= hw["disk_free_gb"]]
    full = [e for e in fits if e["hours_all"] <= a.hours]
    print("\n  Recommendation for", a.hours, "hours:")
    if full:
        best = min(full, key=lambda e: (e["budget"] != "overnight", e["lanes"]))
        rec = f"python -m atari.overnight --budget {best['budget']} --lanes {best['lanes']} --threads {a.threads}"
        print(f"    everything fits: {rec}")
    elif fits:
        fastest = min(fits, key=lambda e: e["hours_all"])
        lanes = fastest["lanes"]
        bench = next(x for x in benches if x["lanes"] == lanes)
        scale = next((sc for sc in np.arange(0.95, 0.09, -0.05)
                      if estimate("overnight_small", bench, round(sc, 2))["hours_all"] <= a.hours), None)
        print("    the full suite does not fit at either budget.")
        if scale is not None:
            e = estimate("overnight_small", bench, round(scale, 2))
            rec = f"python -m atari.overnight --budget overnight_small --scale {scale:.2f} --lanes {lanes} --threads {a.threads}"
            print(f"    option 1 (all experiments, fewer steps; documented in run_plan.json): {rec}")
            print(f"      -> {e['hours_all']:.1f} h; Freeway runs {scaled_budget('overnight_small', round(scale, 2))['freeway']:,} steps, "
                  f"shooter runs {scaled_budget('overnight_small', round(scale, 2))['target']:,} steps")
        else:
            rec = None
            print("    even 0.1x of 'overnight_small' does not fit everything.")
        done = [k for k, h in fastest["hours_cumulative_by_priority"].items() if h <= a.hours]
        print(f"    option 2 (full '{fastest['budget']}' budget, priority order, stop starting jobs in time): "
              f"python -m atari.overnight --budget {fastest['budget']} --lanes {lanes} --threads {a.threads} --stop-at <HH:MM>")
        print(f"      -> expected to finish within {a.hours} h: {', '.join(done) if done else 'not even all Freeway runs'}")
        rec = rec or f"python -m atari.overnight --budget {fastest['budget']} --lanes {lanes} --threads {a.threads} --stop-at <HH:MM>"
    else:
        rec = None
        print("    not enough free RAM or disk even for one lane - see the numbers above.")
    report["recommendation"] = rec
    print("  Benchmarks with more lanes than physical cores (or one GPU) usually show little total gain.")

    out = C.ATARI_DIR / "results" / "overnight"
    out.mkdir(parents=True, exist_ok=True)
    (out / "workstation_check.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"\nSaved {out / 'workstation_check.json'}")


if __name__ == "__main__":
    main()
