"""Weight transfer between SB3 DQN models on different Atari games.

SB3's CnnPolicy Q-network (`model.policy.q_net`) has these parameter tensors:

    features_extractor.cnn.0   conv 32 filters 8x8 stride 4   (4 -> 32 channels)
    features_extractor.cnn.2   conv 64 filters 4x4 stride 2
    features_extractor.cnn.4   conv 64 filters 3x3 stride 1
    features_extractor.linear.0  fully connected 3136 -> 512
    q_net.0                    output layer 512 -> one Q-value per action

Method used here (the simplest valid one): FULL transfer. Every tensor above is
copied from the source Q-network into the target's online AND target networks,
after checking that
  1. observation shapes match,
  2. action spaces have the same size AND the same action meanings in the same order
     (the output layer is only copied if action i means the same thing in both games),
  3. every parameter tensor has the same name and shape.
If check 2 fails, only the convolutional + linear feature layers are copied and the
output layer keeps its fresh random initialisation (conv-feature transfer).

Not transferred: the Adam optimiser state, the replay buffer, and the step counter,
so exploration restarts at epsilon = 1.0 in the target game, exactly as for scratch.
"""
import torch

from atari.envs import ale_envs

HEAD_PREFIX = "q_net."


def action_meanings(model) -> list[str]:
    return list(ale_envs(model.get_env())[0].get_action_meanings())


def transfer_weights(source, target, verbose: bool = True) -> dict:
    """Copy the source Q-network into the target model. Returns a report of what was copied."""
    if source.observation_space.shape != target.observation_space.shape:
        raise ValueError(f"Observation shapes differ: {source.observation_space.shape} vs {target.observation_space.shape}")

    src_state = source.policy.q_net.state_dict()
    dst_state = target.policy.q_net.state_dict()
    if src_state.keys() != dst_state.keys():
        raise ValueError("The two Q-networks have different layers")

    src_actions, dst_actions = action_meanings(source), action_meanings(target)
    same_actions = src_actions == dst_actions
    copied, skipped = [], []
    for name, tensor in src_state.items():
        if name.startswith(HEAD_PREFIX) and not same_actions:
            skipped.append(name)                 # incompatible output layer: keep random init
            continue
        if tensor.shape != dst_state[name].shape:
            raise ValueError(f"Shape mismatch in {name}: {tuple(tensor.shape)} vs {tuple(dst_state[name].shape)}")
        dst_state[name] = tensor.clone()
        copied.append(name)

    target.policy.q_net.load_state_dict(dst_state)
    target.policy.q_net_target.load_state_dict(dst_state)   # target network starts identical

    # Verify the copy really happened (in both networks).
    new_online = target.policy.q_net.state_dict()
    new_target = target.policy.q_net_target.state_dict()
    for name in copied:
        assert torch.equal(new_online[name], src_state[name]), f"{name} not loaded into online network"
        assert torch.equal(new_target[name], src_state[name]), f"{name} not loaded into target network"

    report = {
        "method": "full" if same_actions else "conv+linear features only",
        "source_actions": src_actions,
        "target_actions": dst_actions,
        "copied_tensors": copied,
        "skipped_tensors": skipped,
        "n_params_copied": int(sum(src_state[n].numel() for n in copied)),
    }
    if verbose:
        print(f"[transfer] method: {report['method']}; copied {len(copied)} tensors "
              f"({report['n_params_copied']:,} parameters); skipped {skipped or 'none'}; verified equal")
    return report
