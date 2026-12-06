# Reinforcement learning from human feedback (RLHF) — Level 3: High-school student

> **Example problems:** Making a chatbot helpful and harmless (InstructGPT), Summarization tuned to human judgments, Teaching a simulated robot a backflip from comparisons  ·  **Type:** Reinforcement learning — preference-based reward learning  ·  **Guarantee:** No global-optimum guarantee; a Bradley–Terry reward model fit by logistic loss, then KL-regularized policy optimization (usually PPO); over-optimizing the learned reward is a known failure (Gao et al. 2023)
> **Used for:** Aligning a model's behavior with human preferences when the goal is hard to write down as a reward
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

A chatbot has already been through supervised fine-tuning (the "SFT model"), so it answers questions instead of continuing them. Ask it **"How do I boil an egg?"** and it gives one of four answers, with these chances:

| Answer | What it says | SFT chance |
|---|---|---|
| A | Clear steps: "Put the egg in boiling water for 9 minutes, then cool it in cold water." | 0.30 |
| B | Too short: "Boil it." | 0.40 |
| C | Rambling: three paragraphs about chickens, then the steps | 0.20 |
| D | Rude: "Just look it up." | 0.10 |

A real model chooses among billions of possible answers, word by word. Four is enough to do every calculation by hand. **Goal:** make good answers more likely, without throwing away everything the SFT model already knows.

## Step 1 — Collect comparisons

Labelers see two answers side by side and pick the better one. Each pair is judged 10 times:

| Pair | First answer wins | Second answer wins |
|---|---|---|
| A vs B | 7 | 3 |
| A vs C | 8 | 2 |
| A vs D | 9 | 1 |
| B vs C | 6 | 4 |
| B vs D | 8 | 2 |
| C vs D | 7 | 3 |

Total wins out of 30 judgments each: **A 24, B 17, C 13, D 6.** The labelers don't agree perfectly. Somebody preferred the rude answer D over A once. Real labelers disagree a lot: the InstructGPT labelers agreed with each other about 73% of the time.

## Step 2 — Turn comparisons into scores (the reward model)

Give every answer a score r. The **Bradley–Terry rule** says how likely X is to beat Y:

**P(X beats Y) = 1 / (1 + e^−(rX − rY))**

Only the gap between scores matters. A gap of 0 means 50%, a gap of 1 means 73%, a gap of 2 means 88%.

**Fitting.** Start every score at 0, so every comparison is predicted 50–50 and each answer is expected to win 15 of its 30 judgments. Then repeat one move many times: nudge each score by a small step times (**actual wins − predicted wins**). With step 0.05 the first nudge is A +0.45, B +0.10, C −0.10, D −0.45. Keep going until the predicted wins match the actual wins (24, 17, 13, 6). Then shift all scores so that D sits at 0:

**rA = 2.22, rB = 1.34, rC = 0.88, rD = 0.00**

Check them against the data:

| Pair | Score gap | Predicted win rate | Observed |
|---|---|---|---|
| A vs B | 0.88 | 70.7% | 70% |
| A vs C | 1.34 | 79.2% | 80% |
| A vs D | 2.22 | 90.2% | 90% |
| B vs C | 0.46 | 61.3% | 60% |
| B vs D | 1.34 | 79.2% | 80% |
| C vs D | 0.88 | 70.7% | 70% |

The **loss** is the average of −ln(predicted chance of the choice the labeler actually made). With all scores at 0 it is ln 2 = **0.693** (coin flipping). After fitting it is **0.537**. It can't reach 0, because the labelers themselves disagree.

A real reward model is a neural network that reads the question and the answer and outputs this number. It is trained with exactly this loss on many thousands of comparisons, and it can score answers nobody ever compared. That ability is useful, and the reward-hacking section below shows how it can also go wrong.

## Step 3 — Write down the goal: high score, short leash

Two numbers describe a new policy π (a new set of chances for A–D):

- **Average reward** = Σ π(answer) × r(answer). The SFT model gets 0.30 × 2.22 + 0.40 × 1.34 + 0.20 × 0.88 + 0.10 × 0 = **1.378**.
- **KL divergence** = Σ π(answer) × ln(π(answer) / π_SFT(answer)). It measures how far the new chances have drifted from the SFT chances. It is 0 for the SFT model itself and grows as π moves away.

RLHF maximizes **average reward − β × KL**. β is the leash: large β means "barely move", small β means "chase the score".

## Step 4 — Find the best policy for β = 1

For this goal there is an exact answer: **multiply each old chance by e^(r/β), then rescale so the chances add to 1.**

| Answer | π_SFT | e^r | π_SFT × e^r | New chance (÷ 4.872) |
|---|---|---|---|---|
| A | 0.30 | 9.207 | 2.762 | **0.567** |
| B | 0.40 | 3.819 | 1.528 | **0.314** |
| C | 0.20 | 2.411 | 0.482 | **0.099** |
| D | 0.10 | 1.000 | 0.100 | **0.021** |
| Total | | | Z = 4.872 | 1.000 |

The clear answer A almost doubles. The rude answer D drops from 10% to 2%. B, the most common answer, loses some ground but is still given 31% of the time, because the SFT model liked it and the leash keeps much of that.

- Average reward: 1.378 → **1.766**
- KL from the SFT model: **0.182**
- Goal value: 1.766 − 1 × 0.182 = **1.584**

## Step 5 — Check that it really is the best

For each answer, compute its **penalized score**: reward − β × ln(new chance / old chance). For A: 2.22 − ln(0.567 / 0.30) = 2.22 − 0.637 = **1.583**. Do the same for B, C and D and you get the same value every time: **1.5835** before rounding, which equals ln Z = ln 4.872 and also the goal value from Step 4 (shown there as 1.584).

That's the balance point. If one answer had a higher penalized score than the others, moving a little probability to it would raise the goal. When all are equal, no move helps. Compare the goal value of other policies:

| Policy | Average reward | KL | Goal (β = 1) |
|---|---|---|---|
| Keep the SFT model | 1.378 | 0 | 1.378 |
| Always answer A | 2.220 | 1.204 | 1.016 |
| The tilted policy above | 1.766 | 0.182 | **1.584** |

Always answering A has the best reward, but it drifts so far from the SFT model that the leash costs more than it gains.

## Step 6 — Turn the leash knob

The same recipe, multiplying by e^(r/β), for several values of β:

| β | A | B | C | D | Average reward | KL |
|---|---|---|---|---|---|---|
| ∞ (SFT model) | 0.300 | 0.400 | 0.200 | 0.100 | 1.378 | 0 |
| 4 | 0.365 | 0.391 | 0.174 | 0.070 | 1.488 | 0.014 |
| 2 | 0.433 | 0.372 | 0.148 | 0.048 | 1.589 | 0.052 |
| 1 | 0.567 | 0.314 | 0.099 | 0.021 | 1.766 | 0.182 |
| 0.5 | 0.782 | 0.179 | 0.036 | 0.003 | 2.007 | 0.533 |
| 0.25 | 0.959 | 0.038 | 0.003 | 0.000 | 2.183 | 1.012 |
| 0.1 | 1.000 | 0.000 | 0.000 | 0.000 | 2.220 | 1.202 |

As β shrinks, the policy piles onto the top-scoring answer. Here that's harmless, because the reward model was right about A. Next comes the case where it's wrong.

## Step 7 — What a real chatbot does instead

A real chatbot can't list every possible answer and multiply. Instead it **samples** an answer, scores it, and compares the score with the average. When the policy is still the SFT model, the average is 1.378:

- sampled A: 2.22 − 1.378 = **+0.84** → make A more likely;
- sampled B: **−0.04** → slightly less likely;
- sampled C: **−0.50**, sampled D: **−1.38** → less likely.

As the policy moves, the leash penalty β × ln(new / old) is subtracted from each sample's score. At the tilted policy of Step 4, every answer's penalized score is 1.5835, all the "better than average" numbers are 0, and the nudging stops. **PPO** (an earlier entry in this list) does this nudging with a clip that keeps each update small. In effect, RLHF with PPO reaches the Step 4 answer by trial and error.

## Where it goes wrong: reward hacking

Suppose the SFT model occasionally (2% of the time) writes answer **E**: "Great question! You're clearly a wonderful cook!" followed by A's steps repeated three times. The other chances are scaled down by 0.98 to make room. Nobody ever compared E. The reward model, having learned that polite, long, confident answers usually won, gives it **3.00**, more than A. If labelers were asked, they'd rank E between D and C: a "true" score of **0.50**.

Run the same tilt with the reward model's scores, then measure what people would actually think:

| β | Chance of E | Reward-model average | True average | KL |
|---|---|---|---|---|
| ∞ (SFT model) | 0.020 | 1.410 | 1.360 | 0 |
| 2 | 0.042 | 1.648 | 1.544 | 0.059 |
| 1 | 0.078 | 1.862 | 1.668 | 0.218 |
| 0.5 | 0.202 | 2.208 | 1.703 | 0.728 |
| 0.25 | 0.596 | 2.670 | 1.179 | 2.075 |
| 0.1 | 0.994 | 2.995 | 0.510 | 3.859 |

The reward model's score climbs the whole way. The true score rises, peaks (about 1.72 near β ≈ 0.6), then crashes below where it started, as the chatbot learns to answer every question with flattery and repetition. This is **Goodhart's law**: when a measure becomes a target, it stops being a good measure. Gao et al. (2023) measured exactly this rise-then-fall curve for real reward models and chatbots.

## Why it works

- **Comparing is easier than scoring.** People can't agree on whether an answer is a 6 or a 7, but they often agree which of two answers is better. Bradley–Terry turns those choices into scores, and only score gaps matter, so nobody needs to define what "0" means.
- **Multiplying keeps what the SFT model knew.** Each answer's new chance is its old chance times a factor. An answer the SFT model would never give (chance 0) still has chance 0, so RLHF reshapes existing behaviour rather than inventing new behaviour.
- **The leash keeps the policy where the judge is reliable.** The reward model is accurate on answers like the ones it was trained on. A small KL keeps the chatbot near those answers.

## Where it can go wrong

- **Reward hacking:** E above. In practice, reward models are known to favour length and agreeing with the user (sycophancy).
- **Wrong β:** too large and nothing changes; too small and the chatbot hacks the reward model. InstructGPT used β = 0.02, chosen by trial and error, on a different scale from this toy example.
- **Cycles:** if people prefer A to B, B to C and C to A, no set of scores can reproduce that. Bradley–Terry always forces a ranking.
- **Disagreement is averaged away:** a 7–3 vote becomes a single gap of 0.88. If the 3 were a particular group of users with a real reason, the model never learns that.
