"""Run the overnight Atari suite in priority order with limited parallelism.

    python -m atari.overnight --budget overnight --lanes 2
    python -m atari.overnight --budget overnight_small --lanes 1 --stop-at 08:30
    python -m atari.overnight --budget overnight_small --scale 0.5     # half the training steps

Each job is one `python -m atari.train --exp <E> --seeds <s> --tag overnight` process,
so its memory is released when it ends and a crash only affects that job. A failed job
is retried (it resumes from its latest checkpoint). Jobs start in this priority order:

    1. Freeway A1, A2, A4 for every seed, then A3 (needs A1 of the same seed)
    2. B1  Demon Attack from scratch
    3. B3  Carnival -> Demon Attack            (trains the Carnival source)
    4. B2  Air Raid -> Demon Attack            (trains the Air Raid source)
    5. B4  Carnival -> Air Raid -> Demon Attack (reuses B3's Carnival source)

Outputs (all under the tag, so the pilot outputs are never touched):
    atari/results/overnight/job_status.csv       one row per job: status, attempts, times
    atari/results/overnight/run_plan.json        the jobs and runs that were planned
    atari/logs/overnight/jobs/<job>.txt          full output of each job (all attempts)
    atari/logs/overnight/hardware_usage.csv      CPU / RAM / GPU use every 60 s
At the end it runs `python -m atari.plot_results --tag overnight`.

Re-running the same command later continues where it stopped: finished runs are skipped.
"""
import argparse
import csv
import json
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta

from atari import configs as C
from atari.hardware import hardware_info, nvidia_smi

# Which training runs each job produces (for the report's completed/incomplete table).
JOB_RUNS = {"A1": ["A1"], "A2": ["A2"], "A3": ["A3"], "A4": ["A4"], "B1": ["B1"],
            "B2": ["SRC_AIRRAID", "B2"], "B3": ["SRC_CARNIVAL", "B3"], "B4": ["SRC_CARNIVAL", "B4_AIRRAID", "B4"]}
# Same-seed ordering. A3 needs A1's finished model. B4 reuses B3's Carnival source, so it
# waits until B3 has ended (if B3 failed, B4 trains or resumes the Carnival source itself).
NEEDS_DONE = {"A3": "A1"}
WAITS_FOR = {"B4": "B3"}


def plan(seeds):
    jobs = [(e, s) for e in ("A1", "A2", "A4") for s in seeds] + [("A3", s) for s in seeds]
    jobs += [(e, s) for e in ("B1", "B3", "B2", "B4") for s in seeds]
    return [f"{e}_seed{s}" for e, s in jobs]


def scaled_budget(name, scale):
    """The budget exactly as atari/train.py --scale computes it."""
    b = dict(C.BUDGETS[name])
    if scale != 1.0:
        for k in ("freeway", "source", "target", "eval_freq", "ckpt_freq"):
            b[k] = max(1_000, int(round(b[k] * scale / 1_000)) * 1_000)
        b["freeway"] = max(3_000, b["freeway"] // 3_000 * 3_000)
    return b


def job_exp(job):
    e, s = job.rsplit("_seed", 1)
    return e, int(s)


class HardwareLogger(threading.Thread):
    """Append CPU %, RAM and per-GPU utilisation/memory to a CSV every `period` seconds."""

    def __init__(self, path, period=60):
        super().__init__(daemon=True)
        self.path, self.period, self.stop = path, period, threading.Event()

    def run(self):
        try:
            import psutil
        except ImportError:
            psutil = None
        new = not self.path.exists()
        with open(self.path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "cpu_percent", "ram_used_gb", "gpu_index", "gpu_util_percent", "gpu_mem_used_mb", "gpu_mem_total_mb"])
            while not self.stop.is_set():
                now = datetime.now().isoformat(timespec="seconds")
                cpu = psutil.cpu_percent(interval=1) if psutil else ""
                ram = round(psutil.virtual_memory().used / 1e9, 2) if psutil else ""
                gpus = nvidia_smi("index,utilization.gpu,memory.used,memory.total")
                for g in gpus or [["", "", "", ""]]:
                    w.writerow([now, cpu, ram, *g])
                f.flush()
                self.stop.wait(self.period)


def main():
    p = argparse.ArgumentParser(description="Overnight Atari suite")
    p.add_argument("--budget", default="overnight", choices=list(C.BUDGETS))
    p.add_argument("--tag", default="overnight")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--lanes", type=int, default=1, help="jobs run at the same time (1-2 recommended)")
    p.add_argument("--threads", type=int, default=2, help="torch CPU threads per job")
    p.add_argument("--retries", type=int, default=2, help="extra attempts for a failed job (resumes from checkpoint)")
    p.add_argument("--stop-at", default=None, help="HH:MM - do not START new jobs after this time")
    p.add_argument("--only", nargs="+", help="run only these experiments, e.g. --only A1 A4 B1")
    p.add_argument("--scale", type=float, default=1.0,
                   help="multiply every training budget (from check_workstation if the full budget does not fit); "
                        "use the same value when re-running to resume")
    a = p.parse_args()

    C.set_output_tag(a.tag)
    for d in (C.RESULTS_DIR, C.LOG_DIR / "jobs", C.CHECKPOINT_DIR):
        d.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in plan(a.seeds) if not a.only or job_exp(j)[0] in a.only]
    stop_at = None
    if a.stop_at:
        h, m = map(int, a.stop_at.split(":"))
        stop_at = datetime.now().replace(hour=h, minute=m, second=0, microsecond=0)
        if stop_at <= datetime.now():
            stop_at += timedelta(days=1)

    (C.RESULTS_DIR / "run_plan.json").write_text(json.dumps({
        "created": datetime.now().isoformat(timespec="seconds"), "budget_name": a.budget,
        "budget": scaled_budget(a.budget, a.scale), "scale": a.scale, "seeds": a.seeds, "lanes": a.lanes, "threads": a.threads,
        "jobs": jobs, "runs": {j: [f"{r}_seed{job_exp(j)[1]}" for r in JOB_RUNS[job_exp(j)[0]]] for j in jobs},
        "hardware": hardware_info()}, indent=2, default=str))

    status = {j: {"job": j, "status": "pending", "attempts": 0, "start": "", "end": "", "returncode": ""} for j in jobs}
    status_path = C.RESULTS_DIR / "job_status.csv"

    def save_status():
        with open(status_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(next(iter(status.values())).keys()))
            w.writeheader()
            w.writerows(status.values())

    def dep_status(job, table):
        e, s = job_exp(job)
        return status.get(f"{table[e]}_seed{s}", {}).get("status") if e in table else None

    def deps_done(job):
        need, wait = dep_status(job, NEEDS_DONE), dep_status(job, WAITS_FOR)
        return need in (None, "done") and wait in (None, "done", "failed", "blocked")

    def dep_failed(job):
        return dep_status(job, NEEDS_DONE) in ("failed", "blocked")

    # `kill <pid>` (SIGTERM) stops cleanly like Ctrl-C: running jobs are terminated and resume next time.
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    logger = HardwareLogger(C.LOG_DIR / "hardware_usage.csv")
    logger.start()
    running = {}          # job -> (Popen, log file)
    print(f"[overnight] {len(jobs)} jobs, budget '{a.budget}', {a.lanes} lane(s), outputs tagged '{a.tag}'")
    try:
        while True:
            # collect finished jobs
            for job, (proc, logf) in list(running.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                logf.close()
                del running[job]
                st = status[job]
                st.update(end=datetime.now().isoformat(timespec="seconds"), returncode=rc)
                if rc == 0:
                    st["status"] = "done"
                elif st["attempts"] <= a.retries:
                    st["status"] = "pending"          # retried: resumes from its checkpoint
                else:
                    st["status"] = "failed"
                print(f"[overnight] {job}: exit {rc} -> {st['status']}")
                save_status()
            for job, st in status.items():
                if st["status"] == "pending" and dep_failed(job):
                    st["status"] = "blocked"
            # start new jobs
            may_start = stop_at is None or datetime.now() < stop_at
            for job in jobs:
                if len(running) >= a.lanes or not may_start:
                    break
                st = status[job]
                if st["status"] != "pending" or not deps_done(job):
                    continue
                e, s = job_exp(job)
                st["attempts"] += 1
                st.update(status="running", start=datetime.now().isoformat(timespec="seconds"), end="", returncode="")
                logf = open(C.LOG_DIR / "jobs" / f"{job}.txt", "a")
                logf.write(f"\n===== attempt {st['attempts']} started {st['start']} =====\n")
                logf.flush()
                cmd = [sys.executable, "-u", "-m", "atari.train", "--exp", e, "--seeds", str(s), "--budget", a.budget,
                       "--tag", a.tag, "--threads", str(a.threads), "--scale", str(a.scale)]
                running[job] = (subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT), logf)
                print(f"[overnight] {datetime.now():%H:%M} start {job} (attempt {st['attempts']})")
                save_status()
            if not running:     # nothing running and nothing could be started: finished
                pending = [j for j, st in status.items() if st["status"] == "pending"]
                for j in pending:
                    status[j]["status"] = "not started (stop time)" if not may_start else "blocked"
                break
            time.sleep(10)
    except KeyboardInterrupt:
        print("[overnight] interrupted - stopping running jobs (they resume from checkpoints next time)")
        for job, (proc, logf) in running.items():
            proc.terminate()
            status[job].update(status="interrupted", end=datetime.now().isoformat(timespec="seconds"))
        for proc, _ in running.values():
            proc.wait(timeout=60)
    finally:
        save_status()
        logger.stop.set()
    print("[overnight] job summary:")
    for st in status.values():
        print(f"  {st['job']:14s} {st['status']:12s} attempts={st['attempts']}")
    subprocess.run([sys.executable, "-m", "atari.plot_results", "--tag", a.tag])


if __name__ == "__main__":
    main()
