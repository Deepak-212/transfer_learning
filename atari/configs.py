"""All settings for the Atari experiments in one place.

Edit this file (or pass --steps on the command line) to change budgets.
"""
from pathlib import Path

ATARI_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ATARI_DIR / "results"
CHECKPOINT_DIR = ATARI_DIR / "checkpoints"
LOG_DIR = ATARI_DIR / "logs"          # TensorBoard + Monitor files
OUTPUT_TAG = ""                       # "" = pilot folders above


def set_output_tag(tag: str) -> None:
    """Send results, checkpoints and logs to <folder>/<tag>/ (e.g. "overnight") so a new
    batch of runs never reads or overwrites the pilot outputs."""
    global RESULTS_DIR, CHECKPOINT_DIR, LOG_DIR, OUTPUT_TAG
    OUTPUT_TAG = tag or ""
    RESULTS_DIR = ATARI_DIR / "results" / OUTPUT_TAG
    CHECKPOINT_DIR = ATARI_DIR / "checkpoints" / OUTPUT_TAG
    LOG_DIR = ATARI_DIR / "logs" / OUTPUT_TAG

# --------------------------------------------------------------------------------------
# Environments. mode/difficulty None = the game's default.
# --------------------------------------------------------------------------------------
# A2 uses FREEWAY_STAGES (easy -> medium -> hard); A4 trains on FREEWAY_HARD from scratch.
# Freeway: mode number is NOT a difficulty level. We ranked flavours with a fixed
# "always press UP" policy (ALE/Freeway-v5, 3 seeds; random play scores 0 everywhere):
#   mode 0 / diff 0 (default): 21     mode 2 / diff 0: 8     mode 2 / diff 1: 0
# Running straight up works on the default and fails completely on mode 2 / diff 1,
# where the agent must time its crossings. Re-checked by `python -m atari.envs`.
FREEWAY_EASY = {"name": "Freeway m0 d0 (easy)", "game": "Freeway", "mode": 0, "difficulty": 0}
FREEWAY_MEDIUM = {"name": "Freeway m2 d0 (medium)", "game": "Freeway", "mode": 2, "difficulty": 0}
FREEWAY_HARD = {"name": "Freeway m2 d1 (hard)", "game": "Freeway", "mode": 2, "difficulty": 1}

# A2: fixed progression, equal thirds of the training budget.
FREEWAY_STAGES = [FREEWAY_EASY, FREEWAY_MEDIUM, FREEWAY_HARD]

# Shooters: default configuration of each game. All three use the same 6 actions in
# the same order (checked in atari/transfer.py before any weights are copied).
AIR_RAID = {"name": "Air Raid", "game": "AirRaid", "mode": None, "difficulty": None}
CARNIVAL = {"name": "Carnival", "game": "Carnival", "mode": None, "difficulty": None}
DEMON_ATTACK = {"name": "Demon Attack", "game": "DemonAttack", "mode": None, "difficulty": None}

# --------------------------------------------------------------------------------------
# DQN (Stable-Baselines3). Based on the RL-Zoo Atari settings, scaled down for short
# budgets: learning starts after 10k steps instead of 100k, and a 50k-transition
# replay buffer (about 1.4 GB with optimize_memory_usage) instead of 100k.
# --------------------------------------------------------------------------------------
DQN_KWARGS = dict(
    learning_rate=1e-4,
    buffer_size=50_000,
    learning_starts=10_000,
    batch_size=32,
    gamma=0.99,
    train_freq=4,
    gradient_steps=1,
    target_update_interval=1_000,
    exploration_fraction=0.1,        # epsilon 1.0 -> 0.01 over the first 10% of a run
    exploration_initial_eps=1.0,
    exploration_final_eps=0.01,
    optimize_memory_usage=True,      # store each frame stack once (halves replay memory)
    replay_buffer_kwargs=dict(handle_timeout_termination=False),  # required by the line above
)

# --------------------------------------------------------------------------------------
# Training budgets in agent steps (1 agent step = 4 game frames). Pick with --budget.
# "test" only checks that everything runs. "short" is a pilot that finishes in about
# 1.5 h per seed on a 2-core CPU (measured: ~69 training steps/s per process).
# "gpu" is a more meaningful first study for a Colab/lab GPU.
# --------------------------------------------------------------------------------------
BUDGETS = {
    "test":  {"freeway": 3_000,   "source": 3_000,   "target": 3_000,   "eval_freq": 1_500,  "eval_episodes": 1, "ckpt_freq": 1_500},
    "short": {"freeway": 100_000, "source": 50_000, "target": 50_000, "eval_freq": 10_000, "eval_episodes": 3, "ckpt_freq": 10_000},
    "gpu":   {"freeway": 1_000_000, "source": 1_000_000, "target": 500_000, "eval_freq": 50_000, "eval_episodes": 5, "ckpt_freq": 100_000},
    # Overnight study (use with --tag overnight): 20-episode deterministic evaluation (ε = 0)
    # with games capped at 5 min of play (18k frames: a greedy agent that never fires would
    # otherwise play the full 30 min of Demon Attack in every evaluation game),
    # the replay buffer saved with each checkpoint so a resumed run continues exactly,
    # and only the last 3 checkpoints kept. A2 gets a third of "freeway" per stage.
    # Run `python -m atari.check_workstation` first: it estimates the runtime of both.
    "overnight":       {"freeway": 1_000_000, "source": 500_000, "target": 500_000, "eval_freq": 100_000,
                        "eval_episodes": 20, "final_episodes": 20, "ckpt_freq": 50_000, "eval_epsilon": 0.0, "eval_max_frames": 18_000,
                        "save_buffer": True, "keep_checkpoints": 3},
    "overnight_small": {"freeway": 500_000, "source": 250_000, "target": 250_000, "eval_freq": 50_000,
                        "eval_episodes": 10, "final_episodes": 20, "ckpt_freq": 25_000, "eval_epsilon": 0.0, "eval_max_frames": 18_000,
                        "save_buffer": True, "keep_checkpoints": 3},
    # Minutes-long rehearsal of the overnight pipeline (numbers meaningless): use with --tag rehearsal.
    "overnight_test":  {"freeway": 6_000, "source": 3_000, "target": 3_000, "eval_freq": 3_000,
                        "eval_episodes": 1, "final_episodes": 2, "ckpt_freq": 1_500, "eval_epsilon": 0.0, "eval_max_frames": 18_000,
                        "save_buffer": True, "keep_checkpoints": 3},
}

# Evaluation protocol, identical for every experiment: full games (no life-loss
# resets), raw unclipped scores, epsilon-greedy with a small fixed epsilon (the
# standard Atari evaluation setting), fixed evaluation seeds.
EVAL_EPSILON = 0.05                   # pilot budgets; the overnight budgets set 0.0 (deterministic)
EVAL_SEED_OFFSET = 10_000
EVAL_MAX_STEPS = 27_000              # 108k frames = 30 minutes of play, the usual cap
EVAL_MAX_FRAMES = 4 * EVAL_MAX_STEPS  # evaluation game cap; the overnight budgets set 18_000 (5 min, Nature DQN)
