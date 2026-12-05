# Proximal policy optimization (PPO) — Level 4: Undergraduate CS

> **Example problems:** Balancing a cart-pole (control), Playing Atari and other video games, Fine-tuning language models with RLHF  ·  **Type:** Reinforcement learning — policy gradient (actor-critic)  ·  **Guarantee:** No global-optimum guarantee; the clipped surrogate keeps each update close to the old policy, a heuristic stand-in for TRPO's monotonic-improvement bound; O(N·T) samples per iteration
> **Used for:** Stable, simple policy-gradient training for control, games and fine-tuning language models
> **Level 4 of 6** — undergrad: MDP statement, policy-gradient surrogate, clipped objective, GAE, full pseudocode, Big-O, correctness intuition, Python, mermaid. See sibling files for other levels.

---

## Problem statement

**Environment:** a Markov decision process (S, A, P, r, γ, ρ₀): states S, actions A, transition kernel P(s′ | s, a), reward r(s, a), discount γ ∈ [0, 1), start distribution ρ₀. Cart-pole has S ⊂ ℝ⁴ (cart position and velocity, pole angle and angular velocity), A = {left, right}, r = 1 per step, termination at |angle| > 12° or |position| > 2.4, truncation at 500 steps.

**Learner:** a stochastic policy π_θ(a | s) (for discrete actions, a softmax over network outputs; for continuous control, a Gaussian) and a value network V_φ(s).

**Goal:** maximize the expected discounted return

J(θ) = E_{τ∼π_θ} [ Σₜ γᵗ r(sₜ, aₜ) ].

**PPO** (Schulman, Wolski, Dhariwal, Radford & Klimov 2017) is an on-policy actor-critic method that, each iteration, collects a batch with π_θ_old and then takes **several epochs** of minibatch gradient steps on a **clipped surrogate objective** that discourages π_θ from moving far from π_θ_old.

## From the policy gradient to the clipped surrogate

**Policy gradient theorem.** With the advantage A^π(s, a) = Q^π(s, a) − V^π(s),

∇_θ J(θ) = E_{s,a∼π_θ} [ ∇_θ log π_θ(a | s) · A^{π_θ}(s, a) ]

(up to the discounted state-visitation weighting, which implementations ignore in practice).

**Surrogate with importance ratios.** Define rₜ(θ) = π_θ(aₜ | sₜ) / π_θ_old(aₜ | sₜ). The *conservative policy iteration* surrogate (Kakade & Langford 2002) is

L^CPI(θ) = Êₜ [ rₜ(θ) Âₜ ].

At θ = θ_old, ∇L^CPI = Êₜ[∇ log π_θ(aₜ|sₜ) Âₜ], the policy gradient. So L^CPI is a first-order model of J around θ_old, which can be reused for several gradient steps as long as θ stays close.

**Clipped surrogate.**

L^CLIP(θ) = Êₜ [ min( rₜ(θ) Âₜ, clip(rₜ(θ), 1 − ε, 1 + ε) Âₜ ) ], ε ≈ 0.2.

It equals L^CPI near rₜ = 1. It is flat (zero gradient) once rₜ > 1 + ε with Âₜ > 0, or rₜ < 1 − ε with Âₜ < 0. It is never larger than L^CPI, so it is a pessimistic bound on the unclipped surrogate.

**Full loss** (shared or separate networks):

L(θ, φ) = −L^CLIP(θ) + c₁ · Êₜ[(V_φ(sₜ) − V̂ₜ^targ)²] − c₂ · Êₜ[H(π_θ(· | sₜ))],

with value-loss weight c₁ (0.5 in Stable-Baselines3, 1 in the paper's Atari runs) and entropy bonus c₂ (0 for the paper's MuJoCo runs, 0.01 for Atari).

**Generalized advantage estimation** (GAE; Schulman, Moritz, Levine, Jordan & Abbeel 2016):

δₜ = rₜ + γ(1 − doneₜ) V(sₜ₊₁) − V(sₜ), Âₜ = Σ_{l≥0} (γλ)ˡ δₜ₊ₗ (cut at episode ends), V̂ₜ^targ = Âₜ + V(sₜ).

λ = 0 gives the one-step TD advantage (low variance, biased by V); λ = 1 gives the Monte Carlo return minus V (unbiased, high variance).

**KL-penalty variant.** The paper's alternative maximizes Ê[rₜÂₜ − β·KL(π_old ‖ π_θ)] and adapts β after each iteration: halve it if the measured KL d < d_targ/1.5, double it if d > 1.5·d_targ. In their MuJoCo comparison, clipping with ε = 0.2 scored best among the variants tested.

## Pseudocode

```
PPO(env, N actors, horizon T, epochs K, minibatch M, ε, γ, λ, c₁, c₂, lr):
    initialize θ (policy), φ (value)
    for iteration = 1, 2, …:
        # 1. Collect N·T transitions with the current policy (on-policy)
        for each actor i = 1..N, for t = 1..T:
            aₜ ∼ π_θ(· | sₜ);  store sₜ, aₜ, log π_θ(aₜ|sₜ), V_φ(sₜ)
            sₜ₊₁, rₜ, terminatedₜ, truncatedₜ ← env.step(aₜ)
        # 2. Advantages (backward pass, O(N·T))
        for t = T..1:
            bootstrap ← 0 if terminatedₜ else V_φ(sₜ₊₁)          # time-limit truncation still bootstraps
            δₜ ← rₜ + γ·bootstrap − V_φ(sₜ)
            Âₜ ← δₜ + γλ·(1 − endₜ)·Âₜ₊₁                          # endₜ = terminated or truncated
        V̂ₜ^targ ← Âₜ + V_φ(sₜ)
        θ_old ← θ                                                # freeze the behaviour policy
        # 3. Optimize the surrogate for K epochs
        for epoch = 1..K:
            for each minibatch B of size M from the N·T samples (shuffled):
                Â ← (Â_B − mean) / std                           # common: per-minibatch normalization
                r ← exp(log π_θ(a|s) − log π_θ_old(a|s))
                L_clip ← mean( min(r·Â, clip(r, 1−ε, 1+ε)·Â) )
                L_V    ← mean( (V_φ(s) − V̂^targ)² )
                H      ← mean entropy of π_θ(·|s)
                loss   ← −L_clip + c₁·L_V − c₂·H
                gradient step on (θ, φ) with Adam(lr), gradients clipped to norm 0.5
            optional: stop the epochs early if the approximate KL(π_old ‖ π_θ) > target
```

Typical settings: N = 1, T = 2048, K = 10, M = 64, ε = 0.2, γ = 0.99, λ = 0.95, lr = 3 × 10⁻⁴ (the paper's MuJoCo settings and Stable-Baselines3's defaults). For Atari the paper used N = 8, T = 128, K = 3, ε = 0.1 annealed to 0, and a learning rate annealed linearly too.

## Complexity

Let C_env be the cost of one environment step and C_net the cost of one forward+backward pass of the networks on one sample.

| Phase | Time per iteration | Memory |
|---|---|---|
| Rollout | O(N·T·(C_env + C_net forward)) | O(N·T·dim S) for the buffer |
| GAE | O(N·T) | O(N·T) |
| Optimization | O(K·N·T·C_net) | O(M·activations) |

**Samples:** N·T new environment steps per iteration, each reused K times. Total gradient work over training is K × (total environment steps) × C_net. On-policy learning discards every batch after K epochs, so PPO's **sample** efficiency is lower than off-policy replay methods (DQN, SAC), though its wall-clock efficiency with fast simulators is often good: the N actors run in parallel.

## Correctness intuition

- **Unbiased direction at the start of each update.** The first gradient step of every iteration is a standard (advantage-weighted) policy-gradient step, because the clip is inactive at r = 1.
- **Why several epochs are safe.** The ratio corrects for the fact that the data came from π_old. That correction is accurate only while π_θ ≈ π_old. The clip removes any incentive to move a sample's probability beyond [1 − ε, 1 + ε], so the optimizer has no reason to exploit the regions where the estimate is unreliable.
- **Pessimism.** min(·, ·) makes L^CLIP ≤ L^CPI. Improvements are under-claimed, never over-claimed, echoing TRPO's lower bound J(π) ≥ L(π) − C·max KL (Level 5).
- **No hard guarantee.** The clip doesn't actually bound the ratio or the KL. Ratios routinely leave [0.8, 1.2] because parameters are shared across states, which is why many implementations add KL-based early stopping. Convergence to a local optimum is not proven for the practical algorithm.

## In Python

```python
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

env = gym.make("CartPole-v1")                  # 500-step cap, reward threshold 475
model = PPO("MlpPolicy", env,
            n_steps=2048, batch_size=64, n_epochs=10,
            gamma=0.99, gae_lambda=0.95, clip_range=0.2,
            learning_rate=3e-4, ent_coef=0.0, vf_coef=0.5,
            seed=0, verbose=0)                 # these are the library defaults, spelled out
model.learn(total_timesteps=100_000)
mean_ret, std_ret = evaluate_policy(model, env, n_eval_episodes=20)
print(mean_ret, std_ret)                       # should approach the 500 cap; varies with seed
```

**Versions.** Stable-Baselines3 1.0 was released in March 2021. Release 2.0.0 (June 2023) switched its backend from OpenAI Gym to **Gymnasium**, the maintained fork, whose 1.0.0 release came in October 2024. Gymnasium's `CartPole-v1` registers `max_episode_steps=500` and `reward_threshold=475.0`. Other widely used references are CleanRL's single-file PPO and the original OpenAI Baselines `ppo2`.

## Control flow

```mermaid
flowchart TD
    A["Initialize policy π_θ and value V_φ"] --> B["Roll out N actors for T steps with π_θ"]
    B --> C["Store states, actions, log-probs, values, rewards, done flags"]
    C --> D["Backward pass: TD errors δ and GAE advantages Â"]
    D --> E["Value targets = Â + V; freeze θ_old = θ"]
    E --> F["Shuffle the N·T samples into minibatches"]
    F --> G["Ratio r = π_θ / π_θ_old on the minibatch"]
    G --> H["Loss = −mean min of r·Â and clip(r)·Â, plus c1·value loss, minus c2·entropy"]
    H --> I["Adam step with gradient-norm clipping"]
    I --> J{"More minibatches or epochs, and KL below target?"}
    J -- yes --> G
    J -- no --> K{"Training budget left?"}
    K -- yes --> B
    K -- no --> L["Output: trained policy π_θ"]
```

## Where it sits

- **Ancestors:** REINFORCE (Williams 1992) is the plain Monte Carlo policy gradient. Actor-critic methods (A2C/A3C; Mnih et al. 2016) add a learned baseline. TRPO (Schulman et al. 2015) adds a hard KL trust region solved with conjugate gradients; PPO replaces it with clipping and first-order SGD.
- **Different family:** value-based DQN (Mnih et al. 2015) and off-policy actor-critics (DDPG, TD3, SAC) reuse replay memories for better sample efficiency, at the cost of more delicate stability.
- **In this registry:** *Reinforcement learning from human feedback (RLHF)*, later in the list, uses PPO with a per-token KL penalty to a reference model to fine-tune *GPT*-style *Transformers*. The policy and value networks themselves are *Multilayer perceptrons* for cart-pole.

## One-line summary

PPO alternates on-policy data collection with K epochs of minibatch Adam on min(r·Â, clip(r, 1 ± ε)·Â) using GAE advantages, plus a value loss and an entropy bonus. It is a first-order, clip-based approximation of a trust region, costing O(K·N·T) network passes per iteration, with no global-optimality or monotonic-improvement guarantee.
