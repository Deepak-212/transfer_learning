"""Curricula over source tasks (Phase 3, controlled extension).

The question is whether *how source tasks are chosen* adds anything beyond weight
transfer itself. Every curriculum gets the same total number of source steps as
the single-source baseline, and the resulting network is then transferred with the
same "full" strategy and target budget.

Source tasks lie on a geometric path from the nominal task towards the target
(the target itself is never used as a source):
    base, base * r^(1/n), base * r^(2/n), ..., base * r^((n-1)/n),    r = target / base

Orderings
    random    : each episode samples a task uniformly (multi-task / domain randomisation)
    fixed     : base -> closest-to-target, equal step share per stage
    reverse   : closest-to-target -> base (control: is the order what matters?)
    adaptive  : base -> closest-to-target, advance once the running training return
                reaches a threshold (or a per-stage cap of 1.5x the equal share is hit)
"""
from __future__ import annotations

import math

import numpy as np

from environments.parametric_cartpole import CartPoleParams, NOMINAL_PARAMS, PARAM_NAMES

CURRICULUM_ORDERINGS = ("random", "fixed", "reverse", "adaptive")


def curriculum_tasks(target: CartPoleParams, n_tasks: int = 3, base: CartPoleParams = NOMINAL_PARAMS) -> list[CartPoleParams]:
    """``n_tasks`` source tasks on the log-space path from ``base`` towards ``target``."""
    tasks = []
    for k in range(n_tasks):
        frac = k / n_tasks
        values = {name: math.exp((1 - frac) * math.log(getattr(base, name)) + frac * math.log(getattr(target, name)))
                  for name in PARAM_NAMES}
        tasks.append(CartPoleParams(**values))
    return tasks


class RandomTaskSampler:
    def __init__(self, tasks: list[CartPoleParams], seed: int = 0):
        self.tasks = tasks
        self.rng = np.random.default_rng(seed + 31_337)

    def __call__(self, episode: int, step: int, last_return: float | None) -> CartPoleParams:
        return self.tasks[int(self.rng.integers(len(self.tasks)))]


class FixedCurriculum:
    """Stages in the given order, ``total_steps / n`` steps each (switches at episode ends)."""

    def __init__(self, tasks: list[CartPoleParams], total_steps: int):
        self.tasks = tasks
        self.stage_steps = max(1, total_steps // len(tasks))

    def __call__(self, episode: int, step: int, last_return: float | None) -> CartPoleParams:
        return self.tasks[min(step // self.stage_steps, len(self.tasks) - 1)]


class AdaptiveCurriculum:
    """Advance to the next stage when the mean return of the last ``window`` training
    episodes on the current stage reaches ``threshold``, or after ``max_stage_frac`` of
    the total budget on that stage. The final stage absorbs any remaining steps."""

    def __init__(self, tasks: list[CartPoleParams], total_steps: int, threshold: float = 400.0,
                 window: int = 10, max_stage_frac: float | None = None):
        self.tasks = tasks
        self.threshold = threshold
        self.window = window
        # Default cap: 1.5x the equal share, so every stage is reached even if none is "solved".
        frac = max_stage_frac if max_stage_frac is not None else 1.5 / len(tasks)
        self.max_stage_steps = int(frac * total_steps)
        self.stage = 0
        self.stage_start = 0
        self.returns: list[float] = []
        self.history: list[dict] = [{"stage": 0, "start_step": 0}]
        self._first_call = True

    def __call__(self, episode: int, step: int, last_return: float | None) -> CartPoleParams:
        if self._first_call:
            self._first_call = False
            return self.tasks[self.stage]
        if last_return is not None:
            self.returns.append(last_return)
        if self.stage < len(self.tasks) - 1:
            solved = len(self.returns) >= self.window and np.mean(self.returns[-self.window:]) >= self.threshold
            timed_out = step - self.stage_start >= self.max_stage_steps
            if solved or timed_out:
                self.stage += 1
                self.stage_start = step
                self.returns = []
                self.history.append({"stage": self.stage, "start_step": step,
                                     "reason": "threshold" if solved else "step_cap"})
        return self.tasks[self.stage]


def make_task_sampler(ordering: str, tasks: list[CartPoleParams], total_steps: int, seed: int = 0, **kwargs):
    if ordering == "random":
        return RandomTaskSampler(tasks, seed)
    if ordering == "fixed":
        return FixedCurriculum(tasks, total_steps)
    if ordering == "reverse":
        return FixedCurriculum(list(reversed(tasks)), total_steps)
    if ordering == "adaptive":
        return AdaptiveCurriculum(tasks, total_steps, **kwargs)
    raise KeyError(f"Unknown curriculum ordering '{ordering}'. Available: {CURRICULUM_ORDERINGS}")
