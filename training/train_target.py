"""Train (fine-tune) an already-initialised agent on a target task with a step budget."""
from __future__ import annotations

from agents.dqn import DQNAgent
from environments.parametric_cartpole import CartPoleParams
from training.loop import TrainingResult, run_dqn


def train_target(
    agent: DQNAgent,
    target_params: CartPoleParams,
    budget: int,
    seed: int,
    eval_every: int = 1_000,
    eval_episodes: int = 10,
    verbose: bool = False,
) -> TrainingResult:
    """Fine-tune ``agent`` on ``target_params`` for ``budget`` environment steps.

    The step-0 evaluation is the zero-shot score of the initialisation. Because no
    schedule depends on ``budget`` (epsilon decay, warm-up and target updates use
    fixed step counts), the evaluation at step N of one long run equals the result of
    a separate run with budget N. One run at the largest budget therefore gives the
    performance at every smaller budget.
    """
    agent.reset_progress()
    return run_dqn(agent, target_params, budget, seed=seed, eval_every=eval_every,
                   eval_episodes=eval_episodes, eval_at_start=True, verbose=verbose)
