# ♟️ Chess RL — Reinforcement Learning Chess Agent

A Reinforcement Learning-based chess agent that learns to play chess through interaction with a custom game environment. The project investigates how policy optimization methods can be applied to a complex strategic environment with a large state and action space.

## 📌 Project Overview

Chess provides a challenging environment for Reinforcement Learning due to its enormous state space, long-term decision making, and strict action constraints.

In this project, chess is formulated as a **Markov Decision Process (MDP)**, where the agent observes the current board state, selects an action, receives a reward, and transitions to a new state.

The primary objective is to train an agent capable of learning useful chess-playing behavior through repeated interaction with the environment rather than relying on manually programmed chess strategies.

## 🧠 Reinforcement Learning Formulation

The chess environment is modeled using the following MDP components:

| Component      | Representation                              |
| -------------- | ------------------------------------------- |
| **State**      | Current 8×8 chess board                     |
| **Action**     | Source–destination square combination       |
| **Reward**     | Feedback based on game outcomes and actions |
| **Transition** | Resulting board position after a move       |
| **Objective**  | Maximize cumulative reward                  |

The agent learns a policy:

[
\pi(a \mid s)
]

that determines the probability of selecting action (a) given the current state (s).

## ⚙️ Model & Environment

The project uses **Proximal Policy Optimization (PPO)** as the primary reinforcement learning algorithm, with **Maskable PPO** used to address the large discrete action space by restricting the policy to legal moves.

### Observation Space

The chess board is represented as an 8×8 numerical matrix:

```text
Box(-6, 6, (8, 8), int8)
```

Different integer values represent different chess pieces and board states.

### Action Space

The environment uses a discrete action space of:

```text
Discrete(4096)
```

representing possible source-to-destination square combinations.

Because only a subset of these actions are legal in any given position, action masking is used to prevent the policy from selecting invalid moves.

## 🎯 Reward Design

The reward function provides feedback to the agent based on the outcome of its actions.

| Event        |                Reward |
| ------------ | --------------------: |
| Illegal move |                    -5 |
| Checkmate    |                  +100 |
| Stalemate    |                   -10 |
| Normal move  | Environment dependent |

The reward structure is designed to discourage invalid actions while providing a strong positive signal for achieving checkmate.

## 🛠️ Tech Stack

* **Python**
* **Gymnasium** — Reinforcement Learning environment
* **python-chess** — Chess rules and game simulation
* **NumPy** — Numerical computation and state representation
* **Stable-Baselines3** — PPO implementation
* **SB3-Contrib** — Maskable PPO

## 📊 Training

The agent is trained through repeated episodes of interaction with the chess environment.

Training involves:

1. Initializing a chess position.
2. Encoding the current board state.
3. Generating legal actions.
4. Selecting an action using the learned policy.
5. Applying the move.
6. Calculating the reward.
7. Updating the policy using PPO.
8. Repeating the process across multiple episodes.

### Current Training Progress

The model has been trained for approximately **493K environment timesteps**.

```text
Total Timesteps: 493,568
Mean Episode Length: 189
Mean Episode Reward: -63.7
```

These results provide a baseline for evaluating the learning behavior of the current environment and reward design.

## 📁 Project Structure

```text
chess-rl/
│
├── environment/
│   └── chess_env.py
│
├── training/
│   └── train.py
│
├── evaluation/
│   └── evaluate.py
│
├── models/
│   └── trained_models/
│
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone <repository-url>
cd chess-rl
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the Agent

```bash
python train.py
```

### 4. Evaluate the Model

```bash
python evaluate.py
```

## 🔬 Key Challenges

The project focuses on several challenges associated with applying Reinforcement Learning to chess:

* Large discrete action space
* Extremely large state space
* Legal-move constraints
* Sparse rewards
* Long-term credit assignment
* Strategic decision making over long episodes
* Balancing exploration and exploitation

These characteristics make chess significantly more challenging than environments with relatively small state and action spaces.

## 🔮 Future Work

Potential extensions include:

* **Self-play training** for continuous opponent generation
* **LSTM-based policies** for capturing temporal dependencies
* Improved board-state encoding
* More sophisticated reward shaping
* Curriculum learning
* Stronger action-masking strategies
* Comparison of PPO with alternative RL algorithms
* Evaluation against traditional chess engines
* Visualization of learned gameplay
* Development of a web-based interface for human-vs-agent gameplay

## 📚 Learning Objectives

This project serves as a practical exploration of:

* Reinforcement Learning
* Markov Decision Processes
* Policy optimization
* PPO
* Action masking
* Custom Gymnasium environments
* State and reward design
* Learning in large discrete action spaces

## 👨‍💻 Author

**K Sai Prabhav**

Computer Science & Engineering
Reinforcement Learning & Machine Learning

---

> **Note:** This project is primarily an exploration of Reinforcement Learning for chess and is not intended to compete with specialized chess engines such as Stockfish.
