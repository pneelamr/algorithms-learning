# Proximal policy optimization (PPO) — Level 2: ELI10

> **Example problems:** Balancing a cart-pole (control), Playing Atari and other video games, Fine-tuning language models with RLHF  ·  **Type:** Reinforcement learning — policy gradient (actor-critic)  ·  **Guarantee:** No global-optimum guarantee; the clipped surrogate keeps each update close to the old policy, a heuristic stand-in for TRPO's monotonic-improvement bound; O(N·T) samples per iteration
> **Used for:** Stable, simple policy-gradient training for control, games and fine-tuning language models
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

A cart sits on a track with a pole balanced on top, hinged at the bottom. Every fiftieth of a second, the computer must choose: **push the cart left or push it right**. It earns 1 point for every moment the pole stays up. The round ends when the pole tips past 12 degrees or the cart runs off the track, or after 500 moments (a perfect score).

Nobody tells the computer the right push. It has to learn from **trial and error**, from points alone. That's **reinforcement learning**. PPO ("Proximal Policy Optimization", Schulman and colleagues at OpenAI, 2017) is one of the most widely used ways to do it.

## The analogy, expanded

Back to balancing a broom. Two helpers live in your head:

- **The player** (the "policy", or actor). It holds your habits: in each situation, how likely you are to push left vs right.
- **The coach** (the "critic"). It looks at a situation and predicts how many more points you'll probably score from here. "Pole nearly upright, cart centred: about 40 more points." "Pole tipping fast: about 2."

After a practice session, the coach reviews each move: **did things go better or worse than I predicted?** That difference is the move's **advantage**. Better than expected means "do more of that move in that situation"; worse means "do less".

PPO's special rule is about **how much** to change. Suppose one move looked amazing. A greedy learner would make it nearly certain right away, and if that judgment was a fluke (practice is noisy), the habits are wrecked and the next practice goes badly. PPO says: **no move's probability may change by more than about 20% per update** (a move picked 50% of the time can go up to about 60%, not 99%). Beyond that limit, the learner simply stops getting credit for pushing further.

## The plain walk-through

1. **Practice.** Play with the current habits for a while, say 2048 moments, possibly across several rounds. Record every situation, move, point and the coach's prediction.
2. **Review.** For each move, work out its advantage: the points that actually followed (with later points counting a little less), compared with what the coach expected. Credit or blame fades as you look further back from a fall.
3. **Update the player, carefully.** Make good moves a bit more likely and bad moves a bit less likely. Stop pushing any move once its probability has changed by about 20% from where practice started.
4. **Update the coach.** Adjust its predictions toward the points that really came.
5. **Reuse the practice a few times** (about 10 passes over the recorded moves), because the 20% rule makes that safe. Then throw the recording away.
6. **Repeat** with the improved habits. On cart-pole, a typical PPO setup reaches near-perfect 500-point rounds within roughly 100 000 practice moments: a few minutes on a laptop.

## Why it matters

- **Stable.** Earlier policy-learning methods could collapse after one bad, oversized update. PPO's small-steps rule makes training much steadier.
- **Simple.** It gets most of the benefit of a mathematically heavier predecessor (TRPO, 2015) with a few lines of ordinary code and a standard optimizer.
- **General.** The same recipe trains cart-poles, simulated robots, video-game players (OpenAI's Dota 2 team, OpenAI Five, was trained with a scaled-up PPO) and real robots trained in simulation.
- **It helped teach chatbots manners.** In "reinforcement learning from human feedback" (RLHF), the "moves" are words, the "points" come from a model of human preferences, and PPO nudges a language model toward answers people rate higher, a little at a time. That's how InstructGPT (2022), a predecessor of ChatGPT, was trained.

## The honest caveats

- **Lots of practice needed.** PPO learns only from fresh practice with its current habits and then discards it. Methods that reuse old experience can need far fewer tries.
- **No promise of the best habits.** It can settle on "good enough", or get stuck.
- **Fussy details.** Results depend on many small choices (how advantages are scaled, learning rates, how often the coach updates). Two "PPO" programs can behave quite differently.
- **It optimizes the points, not your intentions.** If the scoring has a loophole, PPO will find it, whether that's a game glitch or a chatbot learning to sound confident instead of being right.
