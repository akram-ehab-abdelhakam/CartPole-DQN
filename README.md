# The Curious CartPole: Mastering Balance with Deep Q-Learning

**Course:** Computational Cognitive Science (Fall 2026) · **Instructor:** Prof. Alaa E. Abdel-Hakim

A clean, modular **Deep Q-Network (DQN)** implementation in PyTorch that solves Gymnasium's **`CartPole-v1`** control task (solved threshold: **`SOLVED_THRESHOLD = 475`**, maximum episode reward: **500**), paired with multi-seed hyperparameter, replay-buffer, architecture, and exploration-vs-exploitation experiments and a discussion connecting reinforcement learning mechanisms to cognitive neuroscience.

<p align="center">
  <img src="media/cartpole_trained.gif" alt="Trained DQN agent balancing CartPole-v1 for 500 steps" width="480"/>
</p>

---

## Repository Structure

```text
CartPole-DQN/
├── README.md                          # Project overview, setup, results, and usage
├── requirements.txt                   # Python dependencies
├── dqn.py                             # Reusable DQN module (network, replay buffer, training, eval, save/load)
├── CartPole_DQN_Project.ipynb         # Main executed notebook (Stages 1–6)
├── models/
│   └── cartpole_dqn.pth               # Saved best-checkpoint weights + training history
├── media/
│   └── cartpole_trained.gif           # 500-step greedy episode recorded from the saved model
├── report/
│   └── CartPole_DQN_Report.pdf        # Final project report
└── slides/
    └── CartPole_DQN_Presentation.pptx # Project presentation slides
```

* Full project report: [`report/CartPole_DQN_Report.pdf`](report/CartPole_DQN_Report.pdf)
* Presentation slides: [`slides/CartPole_DQN_Presentation.pptx`](slides/CartPole_DQN_Presentation.pptx)

---

## Installation & How to Run

1. **Clone the repository and install dependencies:**

   ```bash
   git clone https://github.com/akram-ehab-abdelhakam/CartPole-DQN.git
   cd CartPole-DQN
   pip install -r requirements.txt
   ```

2. **Run the full Jupyter notebook:**

   ```bash
   jupyter notebook CartPole_DQN_Project.ipynb
   ```

   Or train an agent directly from Python using `dqn.py`:

   ```python
   from dqn import train_dqn, evaluate_model, SOLVED_THRESHOLD

   best_model, last_model, history = train_dqn(episodes=500, seed=0, val_episodes=10, return_both=True)
   score = evaluate_model(best_model, episodes=20, seed=12345)
   print(f"20-episode test score: {score:.2f} (solved >= {SOLVED_THRESHOLD})")
   ```

---

## How to Load the Saved Model

```python
from dqn import load_model, evaluate_model

model, history = load_model("models/cartpole_dqn.pth")
score = evaluate_model(model, episodes=20, seed=12345)
print(f"Loaded checkpoint (episode {history['best_episode']}): {score:.1f} / 500.0")
```

---

## Results Summary

### Main 500-Episode Agent (`seed = 0`, `SOLVED_THRESHOLD = 475`)

Because DQN validation fluctuates during training (**48.6 to 500.0** across periodic 10-episode checks), we evaluate **both** the best validation checkpoint and the final-episode model on 20 fresh seeded test episodes:

| Agent / Checkpoint | Evaluation Setup | Mean Reward | Reaches 475? |
|---|---|---:|---|
| Random agent baseline | 100 episodes | **23.0** (min 8, max 73) | No |
| **Trained DQN — best checkpoint (episode 325)** | **20 fresh episodes (`epsilon = 0`)** | **500.00** | **Yes** |
| Trained DQN — final-episode model (episode 499) | 20 fresh episodes (`epsilon = 0`) | **84.45** | No |

### Stage 5 Multi-Seed Experiments (150 Episodes × 5 Seeds `[0, 1, 2, 3, 4]`)

Primary metric: **`final_greedy_eval`** (`epsilon = 0` on 10 fresh episodes in a separate environment, reported as `mean ± std` across 5 seeds). `final_train` (last 20 training episodes) is affected by ongoing `epsilon` exploration.

| Experiment | Setting | Greedy Eval (`epsilon = 0`) | Final Train (affected by `epsilon`) | Seeds Reaching 475 |
|---|---|---:|---:|---:|
| **LR × Hidden (best)** | `lr = 1e-4, hidden = 128` | **383.5 ± 47.7** | 136.7 ± 18.4 | 0/5 |
| LR × Hidden (runner-up) | `lr = 1e-4, hidden = 256` | **352.4 ± 124.6** | 113.6 ± 11.6 | 1/5 |
| LR × Hidden (default) | `lr = 1e-3, hidden = 128` | **284.0 ± 128.9** | 80.0 ± 33.1 | 1/5 |
| LR × Hidden (high LR) | `lr = 1e-2, hidden = 128` | **210.5 ± 169.7** | 37.9 ± 8.0 | 1/5 |
| **Replay Buffer** | `500` / `2,000` / `10,000` / `50,000` | `263.2 ± 136.9` / `202.1 ± 39.2` / **`284.0 ± 128.9`** / **`284.0 ± 128.9`** | `84.1` / `64.6` / `80.0` / `80.0` | `1/5` / `0/5` / `1/5` / `1/5` |
| **Architecture** | `Shallow (128-128)` | **284.0 ± 128.9** | 80.0 ± 33.1 | 1/5 |
| Architecture | `Deep (256-128-64)` | **294.7 ± 123.9** | 65.2 ± 13.9 | 1/5 |
| Architecture | `Wide (512)` | **229.8 ± 52.5** | 101.7 ± 20.6 | 0/5 |
| **Exploration (`epsilon_decay`)** | `fast (30)` / `medium (100)` / `slow (400)` | `257.2 ± 48.7` / `256.2 ± 76.5` / **`279.6 ± 124.8`** | **`204.3 ± 47.4`** / `118.6 ± 20.6` / `47.6 ± 3.8` | `0/5` / `0/5` / `1/5` |

---

## Team Members

| # | Name | Student ID |
|---|---|---|
| 1 | Soliman Walid | 4241117 |
| 2 | Akram Ehab | 4241078 |
| 3 | Ahmed Mohamed | 4241077 |
| 4 | Hesham Hussein | 4241084 |
| 5 | Mariam Mohamed | 4241110 |
| 6 | Aya Alaa | 4241113 |
| 7 | Haneen Mohamed | 4241098 |
| 8 | Alaa Mostafa | 4241093 |
