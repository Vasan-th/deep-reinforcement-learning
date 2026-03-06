# Deep Reinforcement Learning — Implementations

PyTorch implementations of core deep RL algorithms, built as part of the [CS285 (UC Berkeley Deep RL)](https://rail.eecs.berkeley.edu/deeprlcourse/) curriculum. Each section includes the agent implementation, the training loop, and experiment results across standard MuJoCo/Gym environments.

---

## HW1 — Behavioral Cloning & DAgger

**File:** [`hw1_behavioral_cloning/cs285/policies/MLP_policy.py`](hw1_behavioral_cloning/cs285/policies/MLP_policy.py)

### What's implemented
- **Gaussian MLP policy** for continuous action spaces (Ant-v4, Hopper-v4):
  - `forward()`: outputs a `Normal(mean, std)` distribution over actions via an MLP
  - `update()`: MLE-based supervised loss — maximizes log-probability of expert actions
  - `get_action()`: samples from the policy distribution at inference time

- **DAgger** (Dataset Aggregation): iterative data collection where the policy rolls out in the environment and human/expert labels are aggregated to close the training/inference distribution gap

### Key implementation: policy update
```python
def update(self, observations, actions):
    distribution = self.forward(observations)
    loss = -distribution.log_prob(actions).sum()    # NLL loss over expert actions
    self.optimizer.zero_grad()
    loss.backward()
    self.optimizer.step()
    return {'Training Loss': ptu.to_numpy(loss)}
```

### Experiments
Run on **Ant-v4** and **Hopper-v4** with expert data from pre-trained policies:
- BC: direct imitation, suffers from compounding errors on longer horizons
- DAgger: iterative aggregation, recovers from distributional shift

---

## HW2 — Policy Gradients

**Files:**
- [`hw2_policy_gradients/cs285/agents/pg_agent.py`](hw2_policy_gradients/cs285/agents/pg_agent.py) — PG agent with RTG, baseline, and GAE
- [`hw2_policy_gradients/cs285/networks/policies.py`](hw2_policy_gradients/cs285/networks/policies.py) — MLP policy (discrete + continuous)
- [`hw2_policy_gradients/cs285/networks/critics.py`](hw2_policy_gradients/cs285/networks/critics.py) — Value network (critic/baseline)

### What's implemented
- **REINFORCE** with trajectory-based and reward-to-go returns
- **Baseline subtraction** using a learned value critic (reduces variance without bias)
- **Generalized Advantage Estimation (GAE)** with tunable λ
- **Advantage normalization** for stable gradient updates
- Both **discrete** (CartPole) and **continuous** (HalfCheetah, LunarLander, InvertedPendulum) action spaces

### Key implementations

**Discounted reward-to-go:**
```python
def _discounted_reward_to_go(self, rewards):
    return np.array([
        np.sum((self.gamma ** np.arange(len(rewards[t:]))) * rewards[t:])
        for t in range(len(rewards))
    ])
```

**GAE (Generalized Advantage Estimation):**
```python
for i in reversed(range(batch_size)):
    td_error = rewards[i] + self.gamma * values[i+1] * (1 - terminals[i]) - values[i]
    advantages[i] = td_error + self.gamma * self.gae_lambda * advantages[i+1] * (1 - terminals[i])
```

**Actor update (weighted MLE):**
```python
log_probs = distribution.log_prob(actions)
loss = -(log_probs * advantages).mean()
```

**Critic update (TD regression):**
```python
values = self.network(obs).squeeze(-1)
loss = F.mse_loss(values, q_values)
```

### Experiments

![Learning Curves](hw2_policy_gradients/hw2_learning_curves.png)

Ablation experiments across 4 environments:

| Environment | Ablations |
|-------------|-----------|
| **CartPole-v0** | Baseline on/off × RTG on/off × advantage normalization |
| **HalfCheetah-v4** | Baseline learning rate, gradient steps, normalization |
| **LunarLander-v2** | GAE λ ∈ {0, 0.95, 0.98, 0.99, 1.0} |
| **InvertedPendulum-v4** | Default (5 seeds) vs. GAE configurations |

---

## Setup

```bash
# For HW1 (Behavioral Cloning)
cd hw1_behavioral_cloning
pip install -r requirements.txt
python cs285/scripts/run_hw1.py \
    --expert_policy_file cs285/policies/experts/Ant.pkl \
    --env_name Ant-v4 --exp_name bc_ant --n_iter 1 \
    --expert_data cs285/expert_data/expert_data_Ant-v4.pkl

# For HW2 (Policy Gradients)
cd hw2_policy_gradients
pip install -r requirements.txt
python cs285/scripts/run_hw2.py \
    --env_name CartPole-v0 --exp_name pg_cartpole \
    --n_iter 100 --use_reward_to_go --use_baseline
```

## Requirements

- Python 3.9+, PyTorch ≥ 2.0
- MuJoCo (for HalfCheetah, Ant, Hopper, InvertedPendulum)
- Gymnasium (CartPole, LunarLander)
