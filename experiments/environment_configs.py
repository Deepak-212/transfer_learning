"""Source/target task definitions and experiment presets.

Naming: "length_x2" = nominal CartPole with the pole half-length doubled;
"length_x2+force_mag_x0.5" changes two parameters at once.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import product

import pandas as pd

from agents.dqn import DQNConfig
from environments.parametric_cartpole import (
    PARAM_NAMES, CartPoleParams, NOMINAL_PARAMS, dynamics_distance, dynamics_features, param_distance,
)

SCALE_FACTORS = (0.25, 0.5, 2.0, 4.0)
ZERO_SHOT_SCALES = (0.1, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 10.0)
PARAM_LABELS = {"masscart": "Cart mass", "masspole": "Pole mass", "length": "Pole half-length", "force_mag": "Force magnitude"}


@dataclass(frozen=True)
class EnvSpec:
    name: str
    params: CartPoleParams
    scales: tuple = ()                 # ((param, factor), ...) relative to nominal

    @property
    def varied(self) -> tuple:
        return tuple(p for p, _ in self.scales)

    def row(self, base: CartPoleParams = NOMINAL_PARAMS) -> dict:
        return {
            "target": self.name,
            "varied": "+".join(self.varied) or "none",
            "n_varied": len(self.scales),
            **{f"scale_{p}": dict(self.scales).get(p, 1.0) for p in PARAM_NAMES},
            **self.params.to_dict(),
            **dynamics_features(self.params),
            "dynamics_distance": dynamics_distance(base, self.params),
            "param_distance": param_distance(base, self.params),
        }


def _fmt(x: float) -> str:
    return f"{x:g}"


def make_spec(base: CartPoleParams = NOMINAL_PARAMS, **factors: float) -> EnvSpec:
    if not factors:
        return EnvSpec("nominal", base, ())
    scales = tuple((p, float(factors[p])) for p in PARAM_NAMES if p in factors)
    name = "+".join(f"{p}_x{_fmt(f)}" for p, f in scales)
    return EnvSpec(name, base.scaled(**factors), scales)


def spec_from_name(name: str, base: CartPoleParams = NOMINAL_PARAMS) -> EnvSpec:
    if name == "nominal":
        return make_spec(base)
    factors = {}
    for part in name.split("+"):
        param, factor = part.rsplit("_x", 1)
        factors[param] = float(factor)
    return make_spec(base, **factors)


def single_param_targets(scales=SCALE_FACTORS, params=PARAM_NAMES) -> list[EnvSpec]:
    return [make_spec(**{p: s}) for p in params for s in scales]


def paired_targets(pairs=(("length", "force_mag"), ("masspole", "length"), ("masscart", "force_mag")),
                   scales=(0.5, 2.0)) -> list[EnvSpec]:
    return [make_spec(**{a: sa, b: sb}) for (a, b) in pairs for sa, sb in product(scales, scales)]


def spec_table(specs: list[EnvSpec]) -> pd.DataFrame:
    return pd.DataFrame([s.row() for s in specs]).drop_duplicates("target").reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Presets
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ExperimentPreset:
    name: str
    seeds: tuple
    dqn: DQNConfig = field(default_factory=DQNConfig)
    # Phase 0: source training (nominal CartPole-v1)
    source_steps: int = 60_000
    source_eval_every: int = 2_000
    source_eval_episodes: int = 10
    # Phase 1: zero-shot sweep
    zero_shot_scales: tuple = ZERO_SHOT_SCALES
    zero_shot_episodes: int = 20
    # Phase 2: transfer + budgeted fine-tuning
    targets: tuple = ()
    strategies: tuple = ("scratch", "full", "partial_first_hidden", "partial_all_hidden")
    target_budget: int = 40_000
    eval_every: int = 1_000
    eval_episodes: int = 5
    report_budgets: tuple = (0, 1_000, 5_000, 20_000, 40_000)
    # Phase 3: curriculum extension
    curriculum_targets: tuple = ()
    curriculum_orderings: tuple = ("random", "fixed", "reverse", "adaptive")
    curriculum_n_tasks: int = 3
    threshold: float = 475.0          # "solved" level for time-to-threshold
    save_target_checkpoints: bool = True   # keep fine-tuned weights (~0.3 MB each) for replay

    def all_target_specs(self) -> list[EnvSpec]:
        return [spec_from_name(n) for n in dict.fromkeys(self.targets + self.curriculum_targets)]

    def updated(self, **changes) -> "ExperimentPreset":
        return replace(self, **changes)


def _names(specs) -> tuple:
    return tuple(s.name for s in specs)


PRESETS: dict[str, ExperimentPreset] = {
    # A few minutes on CPU: checks that every phase runs end to end. Numbers are meaningless.
    "smoke": ExperimentPreset(
        name="smoke", seeds=(0, 1),
        dqn=DQNConfig(hidden_sizes=(64, 64), learning_starts=200, eps_decay_steps=1_000),
        source_steps=3_000, source_eval_every=1_000, source_eval_episodes=3,
        zero_shot_scales=(0.5, 1.0, 2.0), zero_shot_episodes=3,
        targets=("length_x2", "force_mag_x0.5"),
        strategies=("scratch", "full", "partial_all_hidden", "full_keep_buffer"),
        target_budget=2_000, eval_every=500, eval_episodes=2, report_budgets=(0, 1_000, 2_000),
        curriculum_targets=("force_mag_x0.5",), curriculum_n_tasks=2,
    ),
    # Roughly 45-60 min on a 2-vCPU Colab runtime with workers=2. A first real look.
    "quick": ExperimentPreset(
        name="quick", seeds=(0, 1, 2),
        targets=("length_x0.25", "length_x4", "force_mag_x0.25", "masscart_x4"),
        strategies=("scratch", "full", "partial_all_hidden"),
        target_budget=40_000, eval_every=1_000, eval_episodes=5,
        curriculum_targets=("length_x0.25",), curriculum_orderings=("random", "fixed", "adaptive"),
    ),
    # Several hours with 2 workers (resumable): the core study at 5 seeds.
    "standard": ExperimentPreset(
        name="standard", seeds=tuple(range(5)),
        targets=_names(single_param_targets()),
        strategies=("scratch", "full", "partial_first_hidden", "partial_all_hidden", "partial_all_hidden_frozen"),
        target_budget=50_000, eval_every=1_000, eval_episodes=5,
        report_budgets=(0, 1_000, 5_000, 20_000, 50_000),
        curriculum_targets=("length_x0.25", "force_mag_x0.25"),
    ),
    # The full grid from the proposal (10 seeds, pairs, ablations). Split across sessions.
    "full": ExperimentPreset(
        name="full", seeds=tuple(range(10)),
        targets=_names(single_param_targets()) + _names(paired_targets()),
        strategies=("scratch", "full", "partial_first_hidden", "partial_all_hidden",
                    "partial_all_hidden_frozen", "full_low_eps", "full_keep_buffer"),
        target_budget=50_000, eval_every=1_000, eval_episodes=10,
        report_budgets=(0, 1_000, 5_000, 20_000, 50_000),
        curriculum_targets=("length_x0.25", "force_mag_x0.25", "length_x4"),
        save_target_checkpoints=False,     # ~1,400 runs; turn on if you have the disk space
    ),
}


def get_preset(name: str, **overrides) -> ExperimentPreset:
    if name not in PRESETS:
        raise KeyError(f"Unknown preset '{name}'. Available: {list(PRESETS)}")
    return PRESETS[name].updated(**overrides) if overrides else PRESETS[name]
