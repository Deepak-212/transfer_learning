"""Parameterised CartPole environment.

``ParametricCartPoleEnv`` subclasses Gymnasium's ``CartPoleEnv`` and exposes the
four physical parameters studied in this project:

    masscart   cart mass m_c            [kg]   (CartPole-v1 default 1.0)
    masspole   pole mass m_p            [kg]   (default 0.1)
    length     pole HALF-length l       [m]    (default 0.5, Gymnasium convention)
    force_mag  push force magnitude F   [N]    (default 10.0)

Only the dynamics change. The observation space (x, x_dot, theta, theta_dot), the
two-action space, the reward (+1 per step) and the termination thresholds are
identical to CartPole-v1, so a network trained on one parameter setting can be
evaluated or fine-tuned on any other without changing its input or output layer.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import gymnasium as gym
from gymnasium.envs.classic_control.cartpole import CartPoleEnv
from gymnasium.wrappers import TimeLimit

GRAVITY = 9.8                     # same constant Gymnasium uses
MAX_EPISODE_STEPS = 500           # CartPole-v1 time limit
PARAM_NAMES = ("masscart", "masspole", "length", "force_mag")


@dataclass(frozen=True)
class CartPoleParams:
    """Physical parameters of one CartPole task. Defaults reproduce CartPole-v1."""

    masscart: float = 1.0
    masspole: float = 0.1
    length: float = 0.5           # half the pole length
    force_mag: float = 10.0

    def __post_init__(self) -> None:
        for name in PARAM_NAMES:
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and value > 0 and math.isfinite(value)):
                raise ValueError(f"CartPole parameter '{name}' must be a positive finite number, got {value!r}")

    def scaled(self, **factors: float) -> "CartPoleParams":
        """Return a copy with selected parameters multiplied, e.g. ``p.scaled(length=2.0)``."""
        unknown = set(factors) - set(PARAM_NAMES)
        if unknown:
            raise KeyError(f"Unknown parameter(s): {sorted(unknown)}")
        return replace(self, **{k: getattr(self, k) * float(v) for k, v in factors.items()})

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CartPoleParams":
        return cls(**{k: float(d[k]) for k in PARAM_NAMES})


NOMINAL_PARAMS = CartPoleParams()


class ParametricCartPoleEnv(CartPoleEnv):
    """CartPole with configurable cart mass, pole mass, pole half-length and force.

    Parameters can be changed between episodes with :meth:`set_params`, or by passing
    ``options={"params": CartPoleParams(...)}`` to :meth:`reset`. Changing them in the
    middle of an episode is allowed but rarely what you want.
    """

    def __init__(self, params: CartPoleParams | None = None, render_mode: str | None = None, **overrides: float):
        super().__init__(render_mode=render_mode)
        params = params or NOMINAL_PARAMS
        if overrides:
            params = replace(params, **overrides)
        self.set_params(params)

    def set_params(self, params: CartPoleParams) -> None:
        """Overwrite the physical constants used by ``CartPoleEnv.step``."""
        self.params = params
        self.masscart = float(params.masscart)
        self.masspole = float(params.masspole)
        self.length = float(params.length)
        self.force_mag = float(params.force_mag)
        # Derived quantities that the parent class caches in __init__.
        self.total_mass = self.masspole + self.masscart
        self.polemass_length = self.masspole * self.length

    def get_params(self) -> CartPoleParams:
        return self.params

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if options and "params" in options:
            options = dict(options)
            self.set_params(options.pop("params"))
        return super().reset(seed=seed, options=options or None)


def make_cartpole(
    params: CartPoleParams | None = None,
    max_episode_steps: int = MAX_EPISODE_STEPS,
    render_mode: str | None = None,
) -> gym.Env:
    """Create a time-limited parametric CartPole (the same 500-step limit as CartPole-v1)."""
    env = ParametricCartPoleEnv(params=params, render_mode=render_mode)
    return TimeLimit(env, max_episode_steps=max_episode_steps)


ENV_ID = "ParametricCartPole-v0"
if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point=ParametricCartPoleEnv, max_episode_steps=MAX_EPISODE_STEPS)


# --------------------------------------------------------------------------------------
# Physics-based task descriptors
# --------------------------------------------------------------------------------------
def dynamics_features(params: CartPoleParams, gravity: float = GRAVITY) -> dict:
    """Linearise the Gymnasium cart-pole equations about the upright equilibrium.

    With M = m_c + m_p and D = l (4/3 - m_p / M), the linearised pole equation is
        theta_ddot = (g / D) * theta - (F / (M D)) * u,      u in {-1, +1}
    and the cart acceleration per unit action is F/M * (1 + m_p l / (M D)).

    Returns
    -------
    unstable_eig : sqrt(g / D), the open-loop unstable eigenvalue [1/s]. Larger = the pole
                   falls faster, so the task needs quicker corrections.
    pole_authority : F / (M D), angular acceleration one push produces [rad/s^2].
    cart_authority : linear cart acceleration one push produces [m/s^2].
    """
    M = params.masscart + params.masspole
    D = params.length * (4.0 / 3.0 - params.masspole / M)
    return {
        "unstable_eig": math.sqrt(gravity / D),
        "pole_authority": params.force_mag / (M * D),
        "cart_authority": params.force_mag / M * (1.0 + params.masspole * params.length / (M * D)),
    }


def dynamics_distance(a: CartPoleParams, b: CartPoleParams) -> float:
    """Euclidean distance between the log dynamics features of two tasks.

    Log-ratios make the distance scale-free: halving and doubling a quantity are
    equally far from the nominal task.
    """
    fa, fb = dynamics_features(a), dynamics_features(b)
    return math.sqrt(sum(math.log(fb[k] / fa[k]) ** 2 for k in fa))


def param_distance(a: CartPoleParams, b: CartPoleParams) -> float:
    """Euclidean distance between the log raw parameters (a naive baseline distance)."""
    return math.sqrt(sum(math.log(getattr(b, k) / getattr(a, k)) ** 2 for k in PARAM_NAMES))
