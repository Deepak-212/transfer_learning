# Transfer Learning for Deep Q-Networks

When does transferring a pretrained DQN help on a new task, and when does it hurt?

## Benchmarks

- **CartPole dynamics**: transfer across pole length, cart mass and force (full vs. partial transfer vs. scratch). Plain PyTorch DQN. [Details](docs/cartpole.md)
- **Atari Freeway**: difficulty generalisation (easy only, zero-shot on hard, easy → medium → hard curriculum, hard only). Stable-Baselines3 DQN. [Details](atari/README.md)
- **Atari shooters**: cross-game transfer to Demon Attack from Air Raid and Carnival. Stable-Baselines3 DQN. [Details](atari/README.md)

## Quick start

```bash
pip install -r requirements.txt            # CartPole
python -m experiments.run_experiments --preset quick --phase all

pip install -r atari/requirements.txt      # Atari (Python 3.10+)
python -m atari.train --exp freeway --seeds 0 1 2 --budget short
```
