"""
dqn.py - Deep Q-Network (DQN) building blocks for Gymnasium CartPole-v1.

Project: "The Curious CartPole" - Computational Cognitive Science, Fall 2026
(Prof. Alaa E. Abdel-Hakim).

Everything the notebook needs to train, evaluate, save and load an agent is here,
so the notebook only keeps the explanations and the experiments.

Contents
--------
SOLVED_THRESHOLD   average reward at which CartPole-v1 counts as solved (475)
set_seed           make a run repeatable
make_env           create the CartPole-v1 environment
ReplayBuffer       experience replay memory
DQN                the Q-network (with epsilon-greedy action selection)
train_batch        one Bellman / gradient update on a random batch
validate_agent     average reward of the greedy policy (epsilon = 0)
evaluate_model     greedy evaluation on a NEW, seeded environment
train_dqn          the full training loop (target network, epsilon decay, validation)
save_model         save weights + settings + history to a .pth file
load_model         load a model saved with save_model
"""

import copy
import random

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# CartPole-v1 is "solved" when the average reward reaches 475.
# (The smaller threshold that is often quoted belongs to the older CartPole-v0,
#  whose episodes stop at 200 steps instead of 500.)
SOLVED_THRESHOLD = 475


def set_seed(seed):
    """Seed Python, NumPy and PyTorch so that a run can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_env(render_mode=None):
    """Create CartPole-v1.

    No rendering during training (render_mode=None), because drawing frames
    makes training much slower. Use render_mode='rgb_array' to record a GIF.
    """
    return gym.make('CartPole-v1', render_mode=render_mode)


class ReplayBuffer:
    """Fixed-size memory of past transitions (state, action, reward, next_state, done).

    Consecutive steps of an episode are strongly correlated. Training on random
    mini-batches taken from this memory breaks that correlation and makes
    learning more stable.
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0          # index where the next transition is written

    def push(self, state, action, reward, next_state, done):
        """Save one transition. When the buffer is full, overwrite the oldest one."""
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        """Return a random batch as five NumPy arrays."""
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[idx] for idx in indices]
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states),
                np.array(actions),
                np.array(rewards, dtype=np.float32),
                np.array(next_states),
                np.array(dones, dtype=np.float32))

    def __len__(self):
        return len(self.buffer)


class DQN(nn.Module):
    """Fully connected Q-network: state in, one Q-value per action out.

    hidden_dims is a tuple of layer sizes, so deeper or wider networks are easy
    to build: (128, 128) is the handout network, (256, 128, 64) is "Deep" and
    (512,) is "Wide".
    """

    def __init__(self, state_dim, action_dim, hidden_dims=(128, 128)):
        super().__init__()
        layers = []
        in_dim = state_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, action_dim))   # output layer: no activation
        self.network = nn.Sequential(*layers)
        self.action_dim = action_dim

    def forward(self, x):
        return self.network(x)

    def act(self, state, epsilon=0.0):
        """Epsilon-greedy action: random with probability epsilon, else the best Q-value."""
        if np.random.random() < epsilon:
            return np.random.randint(self.action_dim)            # explore
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            return self.forward(state_tensor).argmax().item()      # exploit


def train_batch(q_network, target_network, optimizer, replay_buffer, batch_size, gamma):
    """One gradient step on a random batch from the replay buffer.

    Bellman target:  y = r + gamma * (1 - done) * max_a' Q_target(s', a')
    Loss:            mean squared error between Q(s, a) and y

    Returns (loss, mean absolute TD error). The TD error is the "surprise"
    signal that we compare with dopamine in the discussion.
    """
    states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

    states      = torch.FloatTensor(states)
    actions     = torch.LongTensor(actions).unsqueeze(1)
    rewards     = torch.FloatTensor(rewards).unsqueeze(1)
    next_states = torch.FloatTensor(next_states)
    dones       = torch.FloatTensor(dones).unsqueeze(1)

    # Q(s, a) for the actions that were actually taken
    current_q = q_network(states).gather(1, actions)

    # Bellman target (no gradients flow through the target network)
    with torch.no_grad():
        next_q = target_network(next_states).max(1, keepdim=True)[0]
        target_q = rewards + gamma * next_q * (1 - dones)

    td_error = (target_q - current_q).detach().abs().mean().item()
    loss = nn.MSELoss()(current_q, target_q)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(q_network.parameters(), 1.0)   # gradient clipping for stability
    optimizer.step()

    return loss.item(), td_error


def validate_agent(env, q_network, episodes=10):
    """Average reward of the greedy policy (epsilon = 0, no exploration) on `env`."""
    total_rewards = []
    for _ in range(episodes):
        state, _ = env.reset()
        episode_reward = 0
        terminated = truncated = False
        while not (terminated or truncated):
            action = q_network.act(state, epsilon=0.0)     # no exploration!
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
        total_rewards.append(episode_reward)
    return np.mean(total_rewards)


def evaluate_model(q_network, episodes=20, seed=None):
    """Greedy evaluation on a brand-new environment (never used for training).

    If `seed` is given, the first reset is seeded, so the same model always gets
    the same score. This is how we compare models fairly (for example the best
    checkpoint vs the last model, or a model before and after saving).
    """
    env = make_env()
    if seed is not None:
        env.reset(seed=seed)       # later resets continue from this seeded generator
    score = validate_agent(env, q_network, episodes=episodes)
    env.close()
    return score


def train_dqn(episodes=500, hidden_dims=(128, 128), lr=1e-3, buffer_capacity=10000,
              batch_size=64, gamma=0.99, target_update_freq=10,
              epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=200,
              val_every=25, val_episodes=5, seed=0, verbose=True,
              return_best=True, return_both=False):
    """Train a DQN agent on CartPole-v1.

    Epsilon decays exponentially:
        epsilon = end + (start - end) * exp(-episode / epsilon_decay)

    Every `val_every` episodes the greedy policy is tested on a SEPARATE
    validation environment, and the weights with the best validation score are
    remembered (checkpoint selection).

    Returns
    -------
    return_both=False : (model, history)
        model is the best checkpoint if return_best=True, otherwise the last model.
    return_both=True  : (best_model, last_model, history)
        both models, so the best checkpoint can be compared with the model
        from the final episode.
    """
    set_seed(seed)
    env = make_env()          # environment used for TRAINING
    val_env = make_env()      # separate environment used only for VALIDATION
    env.action_space.seed(seed)
    val_env.reset(seed=seed + 1000)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    q_network = DQN(state_dim, action_dim, hidden_dims)
    target_network = DQN(state_dim, action_dim, hidden_dims)
    target_network.load_state_dict(q_network.state_dict())

    optimizer = optim.Adam(q_network.parameters(), lr=lr)
    replay_buffer = ReplayBuffer(buffer_capacity)

    history = {'train_rewards': [], 'val_rewards': [], 'losses': [], 'td_errors': [], 'epsilons': []}
    best_val, best_state, best_episode = -1.0, None, 0     # best model seen during training

    for episode in range(episodes):
        epsilon = epsilon_end + (epsilon_start - epsilon_end) * np.exp(-episode / epsilon_decay)

        state, _ = env.reset(seed=seed if episode == 0 else None)
        episode_reward = 0
        terminated = truncated = False
        ep_losses, ep_tds = [], []

        while not (terminated or truncated):
            action = q_network.act(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)

            # only a real termination (pole fell / cart out) counts as "done";
            # hitting the 500-step time limit (truncated) is not a failure
            replay_buffer.push(state, action, reward, next_state, terminated)
            state = next_state
            episode_reward += reward

            if len(replay_buffer) >= batch_size:
                loss, td = train_batch(q_network, target_network, optimizer,
                                       replay_buffer, batch_size, gamma)
                ep_losses.append(loss)
                ep_tds.append(td)

        # copy the weights into the target network every few episodes
        if episode % target_update_freq == 0:
            target_network.load_state_dict(q_network.state_dict())

        history['train_rewards'].append(episode_reward)
        history['epsilons'].append(epsilon)
        if ep_losses:
            history['losses'].append(np.mean(ep_losses))
            history['td_errors'].append(np.mean(ep_tds))

        # periodic validation (greedy policy, separate environment)
        if episode % val_every == 0 or episode == episodes - 1:
            val_reward = validate_agent(val_env, q_network, episodes=val_episodes)
            history['val_rewards'].append((episode, val_reward))
            if val_reward > best_val:
                best_val, best_episode = val_reward, episode
                best_state = copy.deepcopy(q_network.state_dict())
            if verbose:
                print(f"Episode {episode:4d} | Train {episode_reward:6.1f} | "
                      f"Val {val_reward:6.1f} | Epsilon {epsilon:.3f}")

    env.close()
    val_env.close()

    history['best_val'], history['best_episode'] = best_val, best_episode

    # build the best-checkpoint model as a separate copy
    best_network = DQN(state_dim, action_dim, hidden_dims)
    best_network.load_state_dict(best_state if best_state is not None else q_network.state_dict())

    if return_both:
        return best_network, q_network, history
    if return_best:
        return best_network, history          # the BEST model, not just the last one
    return q_network, history


def save_model(q_network, history, hidden_dims=(128, 128), path='cartpole_dqn.pth'):
    """Save the weights, the layer sizes and the training history in one file."""
    torch.save({
        'model_state_dict': q_network.state_dict(),
        'hidden_dims': tuple(hidden_dims),
        'history': history,
    }, path)
    print(f"Model saved to {path}")


def load_model(path='cartpole_dqn.pth', state_dim=4, action_dim=2):
    """Load a model saved with save_model. Returns (model, history).

    weights_only=False is needed because the file also stores the history
    dictionary. Only load files that you created yourself.
    """
    checkpoint = torch.load(path, weights_only=False)
    model = DQN(state_dim, action_dim, checkpoint['hidden_dims'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, checkpoint['history']
