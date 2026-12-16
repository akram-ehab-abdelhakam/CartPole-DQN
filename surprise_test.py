"""
surprise_test.py - the team extension: a "Surprise Test" for a trained DQN agent.

Project: "The Curious CartPole" - Computational Cognitive Science, Fall 2026.

Idea
----
Dopamine neurons do not only fire MORE when something is better than expected,
they also pause when something is WORSE than expected. So the sign of the TD
error matters, not only its size.

We take the trained agent (no more learning), let it balance the pole, and then
give the pole one sudden push. At every step we compute the SIGNED TD error

    delta = r + gamma * (1 - done) * max_a' Q(s', a') - Q(s, a)

and look at what happens to it at the moment of the push.

Contents
--------
signed_td_trace   run one episode with a push, return the TD error of every step
run_surprise_test repeat it for many episodes and push sizes, return one table
separation        how well the dip separates "will fall" from "will recover"
"""

import numpy as np
import pandas as pd
import torch

from dqn import make_env

PUSH_STEP = 100        # the push comes at this step, when the agent is already stable
WATCH_STEPS = 100      # we keep watching for this many steps after the push
BASELINE_STEPS = 50    # the normal TD error is the mean of this many steps before the push


def q_values(q_network, state):
    """Q-values of one state as a NumPy array (no gradients)."""
    with torch.no_grad():
        return q_network(torch.FloatTensor(state).unsqueeze(0))[0].numpy()


def signed_td_trace(q_network, seed, push=0.0, gamma=0.99):
    """Run one greedy episode and push the pole once at PUSH_STEP.

    push is added to the pole angular velocity (rad/s); its sign is the direction.
    Returns (deltas, fell): the signed TD error of every step, and whether the
    pole fell (or the cart left the track) before we stopped watching.
    """
    env = make_env()
    state, _ = env.reset(seed=seed)
    deltas, fell = [], False

    for step in range(PUSH_STEP + WATCH_STEPS):
        q_now = q_values(q_network, state)
        action = int(q_now.argmax())                       # greedy, no exploration
        next_state, reward, terminated, truncated, _ = env.step(action)

        if step == PUSH_STEP and push != 0 and not terminated:
            physics = np.array(env.unwrapped.state, dtype=float)
            physics[3] += push                             # index 3 = pole angular velocity
            env.unwrapped.state = tuple(physics)
            next_state = physics.astype(np.float32)        # the agent sees the pushed state

        future = 0.0 if terminated else gamma * q_values(q_network, next_state).max()
        deltas.append(reward + future - q_now[action])

        state = next_state
        if terminated:
            fell = True
            break

    env.close()
    return np.array(deltas), fell


def run_surprise_test(q_network, pushes=(0.0, 0.5, 1.0, 1.5, 2.0), episodes=150, first_seed=2000):
    """Surprise test for every push size. Half of the pushes go left, half go right.

    Returns (table, traces). Each row of the table is one episode:
        dip           TD error at the push minus the normal TD error of that episode
        fell          True if the pole fell within WATCH_STEPS after the push
        steps_to_fall steps between the push and the fall (NaN if it recovered)
    """
    rows, traces = [], []
    for push in pushes:
        for i in range(episodes):
            direction = 1 if i % 2 else -1
            deltas, fell = signed_td_trace(q_network, seed=first_seed + i, push=direction * push)
            if len(deltas) <= PUSH_STEP:
                raise ValueError("The agent fell before the push. The Surprise Test needs an agent "
                                 "that can already balance: train longer or load a saved model.")
            baseline = deltas[PUSH_STEP - BASELINE_STEPS:PUSH_STEP].mean()
            rows.append({
                'push': push,
                'direction': 'right' if direction > 0 else 'left',
                'baseline': baseline,
                'dip': deltas[PUSH_STEP] - baseline,
                'fell': fell,
                'steps_to_fall': len(deltas) - 1 - PUSH_STEP if fell else np.nan,
                'delta_at_fall': deltas[-1] - baseline if fell else np.nan,
            })
            traces.append(deltas - baseline)
    return pd.DataFrame(rows), traces


def separation(table):
    """Chance that a random 'fell' episode has a deeper dip than a random 'recovered' one.

    0.5 = the dip tells us nothing, 1.0 = the dip separates the two groups perfectly
    (this is the AUC of the dip as a warning signal).
    """
    fell = table.loc[table.fell, 'dip'].to_numpy()
    recovered = table.loc[~table.fell, 'dip'].to_numpy()
    return float((fell[:, None] < recovered[None, :]).mean())


if __name__ == '__main__':
    # Run this file directly to repeat the test on the saved model (about a minute, no training).
    from pathlib import Path
    from dqn import load_model

    model, _ = load_model(Path(__file__).parent / 'models' / 'cartpole_dqn.pth')
    print('Running the Surprise Test (750 episodes), please wait...')
    table, _ = run_surprise_test(model)
    pushed = table[table.push > 0]
    recovered, fell = pushed[~pushed.fell], pushed[pushed.fell]
    print(f'Recovered: {len(recovered)} episodes, mean dip {recovered.dip.mean():.1f}   (report: 369, -0.4)')
    print(f'Fell     : {len(fell)} episodes, mean dip {fell.dip.mean():.1f}   (report: 231, -15.7)')
    print(f'Median steps from push to fall: {fell.steps_to_fall.median():.0f}   (report: 5)')
