# Proximal policy optimization (PPO) — Level 3: High-school student

> **Example problems:** Balancing a cart-pole (control), Playing Atari and other video games, Fine-tuning language models with RLHF  ·  **Type:** Reinforcement learning — policy gradient (actor-critic)  ·  **Guarantee:** No global-optimum guarantee; the clipped surrogate keeps each update close to the old policy, a heuristic stand-in for TRPO's monotonic-improvement bound; O(N·T) samples per iteration
> **Used for:** Stable, simple policy-gradient training for control, games and fine-tuning language models
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

**Cart-pole.** At each time step (0.02 s), the agent sees 4 numbers (cart position, cart speed, pole angle, pole spin) and pushes the cart **left** or **right**. Reward: **+1** for every step the pole is still up. The episode ends when the pole tips past 12° or the cart leaves the track, or after 500 steps.

Two small neural networks:

- the **policy** π (the actor): given the 4 numbers, the probability of pushing left or right;
- the **value function** V (the critic): given the 4 numbers, a prediction of the (discounted) points still to come.

Here are the last **5 steps** of one practice episode, ending with the pole falling after step 4:

| Step t | What happened | Action | π_old(action) | Critic's guess V(sₜ) | Reward |
|---|---|---|---|---|---|
| 0 | pole wobbling, agent catches it | right | 0.50 | 3.0 | 1 |
| 1 | pole nearly upright | right | 0.60 | 5.0 | 1 |
| 2 | over-corrects | right | 0.70 | 5.5 | 1 |
| 3 | pole tipping left | left | 0.55 | 3.0 | 1 |
| 4 | too far gone | left | 0.45 | 1.5 | 1 |
| 5 | **fallen**: episode over | — | — | 0 (by definition) | — |

**Settings** (the standard ones): discount **γ = 0.99** (a point one step later is worth 0.99 of a point now), GAE weight **λ = 0.95**, clip range **ε = 0.2**.

## Step 1 — Surprise at each step (TD error)

For each step: what you got (1 point, plus the discounted value of where you landed) minus what the critic expected:

**δₜ = rₜ + γ·V(sₜ₊₁) − V(sₜ)**

| t | Calculation | δₜ |
|---|---|---|
| 0 | 1 + 0.99 × 5.0 − 3.0 | **+2.950** |
| 1 | 1 + 0.99 × 5.5 − 5.0 | **+1.445** |
| 2 | 1 + 0.99 × 3.0 − 5.5 | **−1.530** |
| 3 | 1 + 0.99 × 1.5 − 3.0 | **−0.515** |
| 4 | 1 + 0.99 × 0 − 1.5 | **−0.500** |

Step 0 landed somewhere much better than the critic feared (+2.95). Step 2 landed somewhere much worse (−1.53).

## Step 2 — Spread the blame backwards (advantages with GAE)

A move gets credit not only for its own surprise but also for later surprises, fading by γλ = 0.99 × 0.95 = **0.9405** per step. Work backwards from the end:

**Aₜ = δₜ + 0.9405 × Aₜ₊₁**

| t | Calculation | Advantage Aₜ |
|---|---|---|
| 4 | −0.500 | **−0.500** |
| 3 | −0.515 + 0.9405 × (−0.500) | **−0.985** |
| 2 | −1.530 + 0.9405 × (−0.985) | **−2.457** |
| 1 | +1.445 + 0.9405 × (−2.457) | **−0.865** |
| 0 | +2.950 + 0.9405 × (−0.865) | **+2.136** |

Step 1 looked fine on its own (+1.445), but it led into step 2's over-correction, so overall it was **worse than expected** (−0.865). Step 0 stays clearly good.

**Why λ?** It chooses how much to trust the critic:

| t | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| λ = 0 (only the one-step surprise, trust the critic) | +2.950 | +1.445 | −1.530 | −0.515 | −0.500 |
| λ = 0.95 (PPO's usual choice) | +2.136 | −0.865 | −2.457 | −0.985 | −0.500 |
| λ = 1 (actual discounted points minus V, trust the outcome) | +1.901 | −1.060 | −2.530 | −1.010 | −0.500 |

λ = 0 relies on a possibly wrong critic (bias). λ = 1 relies on one noisy episode (variance). 0.95 sits in between.

## Step 3 — The critic's homework

The critic's target at each step is V(sₜ) + Aₜ: **5.136, 4.135, 3.043, 2.015, 1.000**. Its loss is the average squared miss, (−2.136)² + 0.865² + … averaged = **2.513**. Gradient descent on that loss moves its guesses toward the targets; in particular, it learns that the state at step 2 was worth far less than 5.5.

## Step 4 — Update the policy and measure how far it moved

After a few gradient steps on this batch, the policy's probabilities for the **same actions in the same states** have changed. PPO tracks the **ratio** rₜ = π_new / π_old:

| t | Advantage | π_old | π_new | Ratio rₜ |
|---|---|---|---|---|
| 0 | +2.136 | 0.50 | 0.68 | **1.36** |
| 1 | −0.865 | 0.60 | 0.66 | **1.10** |
| 2 | −2.457 | 0.70 | 0.49 | **0.70** |
| 3 | −0.985 | 0.55 | 0.495 | **0.90** |
| 4 | −0.500 | 0.45 | 0.43 | **0.956** |

(Ratio 1.10 at t = 1 looks wrong-way; it can happen because the same network weights serve all states, and other samples in the batch pull them too.)

## Step 5 — The clipped objective

Plain policy gradient would maximize the average of **rₜ × Aₜ**. PPO maximizes the average of

**min( rₜ × Aₜ, clip(rₜ, 0.8, 1.2) × Aₜ )**

where clip squeezes the ratio into [0.8, 1.2]. Taking the *smaller* of the two is the pessimistic choice.

| t | rₜ × Aₜ | clip(rₜ) × Aₜ | PPO uses | Still pushing this sample? |
|---|---|---|---|---|
| 0 | 1.36 × 2.136 = 2.905 | 1.20 × 2.136 = 2.563 | **2.563** | **No**: good move already up 36%, capped |
| 1 | 1.10 × (−0.865) = −0.952 | 1.10 × (−0.865) = −0.952 | **−0.952** | Yes: bad move went *up*, full penalty, keep correcting |
| 2 | 0.70 × (−2.457) = −1.720 | 0.80 × (−2.457) = −1.965 | **−1.965** | **No**: bad move already down 30%, capped |
| 3 | 0.90 × (−0.985) = −0.887 | same | **−0.887** | Yes: inside the ±20% band |
| 4 | 0.956 × (−0.500) = −0.478 | same | **−0.478** | Yes |

Averages: plain objective **−0.226**, PPO objective **−0.344**. The capped samples (t = 0 and t = 2) contribute a **flat** term: moving their probabilities further earns no extra credit, so the gradient leaves them alone. The remaining samples keep training.

Here is the same rule as a picture, for one sample with advantage +1 or −1:

| Ratio r | 0.6 | 0.8 | 1.0 | 1.2 | 1.4 |
|---|---|---|---|---|---|
| A = +1: PPO term | 0.6 | 0.8 | 1.0 | 1.2 | **1.2** (flat) |
| A = −1: PPO term | **−0.8** (flat) | −0.8 | −1.0 | −1.2 | −1.4 |

Good moves earn credit for becoming more likely only up to +20%. Bad moves earn credit for becoming less likely only down to −20%. But if a change goes the **wrong** way (a good move getting rarer, a bad one more common), the penalty is never capped.

## Step 6 — The full loop

1. Run the current policy for **2048 steps** (several episodes), recording states, actions, π_old, V and rewards.
2. Compute δ, then the advantages with GAE (Steps 1–2), and the critic targets (Step 3). Most implementations also rescale the advantages in each batch to mean 0 and spread 1.
3. For **10 passes**, shuffle the 2048 samples into mini-batches of **64**. On each, take a gradient step on: −(clipped policy objective) + 0.5 × (critic loss) − c × (entropy bonus that keeps some randomness; c = 0 by default in Stable-Baselines3).
4. Throw the 2048 samples away; the new policy becomes π_old; repeat.

Those numbers are the PPO paper's settings for simulated robots, and Stable-Baselines3's defaults. On cart-pole, a perfect episode is 500 steps. With γ = 0.99, the most a critic can ever predict is the discounted sum of 500 ones, about **99.3**.

## Why it works

- **Advantage = "better or worse than usual".** Comparing with the critic's expectation, rather than using raw points, tells each move whether it beat the average for that situation, which cuts the noise enormously.
- **The ratio reuses old data honestly.** The samples were collected by π_old. Multiplying by π_new/π_old reweights them to estimate how π_new would do, as long as π_new stays close to π_old.
- **Clipping keeps it close.** Once a probability has moved 20%, the reweighted estimate gets unreliable, so PPO stops rewarding further movement. That makes it safe to take 10 passes over the same batch.
- **Pessimism protects.** Taking the minimum means the objective never *overstates* the improvement, so the optimizer can't exploit estimation errors in its favour.

## Where it can go wrong

- **The clip is a soft fence.** Ratios can still drift past 1.2 or 0.8 (step 0 reached 1.36), because the network shares weights across states. Implementations often watch the average change and stop the epoch early if it gets too big.
- **Bad critic, bad advantages.** Early in training the critic is poor, and λ = 0.95 still leans on it.
- **Time limit vs failure.** When an episode is cut off at 500 steps, the pole hasn't fallen. Treating that as "game over, V = 0" (like step 5 above) teaches the critic something false. The fix is to bootstrap with V(last state) for time-limit cut-offs.
- **Rewards with loopholes.** On cart-pole the reward is honest. In other tasks, PPO optimizes whatever the reward literally counts.
- **Sample hunger.** Each batch is used for 10 passes and then discarded, so PPO needs many more environment steps than methods with replay memories.
