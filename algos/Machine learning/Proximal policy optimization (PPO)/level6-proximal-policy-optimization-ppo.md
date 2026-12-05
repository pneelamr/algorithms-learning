# Proximal policy optimization (PPO) — Level 6: Researcher / frontier

> **Example problems:** Balancing a cart-pole (control), Playing Atari and other video games, Fine-tuning language models with RLHF  ·  **Type:** Reinforcement learning — policy gradient (actor-critic)  ·  **Guarantee:** No global-optimum guarantee; the clipped surrogate keeps each update close to the old policy, a heuristic stand-in for TRPO's monotonic-improvement bound; O(N·T) samples per iteration
> **Used for:** Stable, simple policy-gradient training for control, games and fine-tuning language models
> **Level 6 of 6** — researcher: what is and isn't proven, the empirical science of PPO, variants, PPO for language models and its critic-free successors, open problems, references, related problems. See sibling files for other levels.

---

## 1. Position: the default on-policy method, under-explained by theory

PPO (Schulman, Wolski, Dhariwal, Radford & Klimov 2017) became the default on-policy deep RL algorithm within a few years of publication. Major uses include:

- simulated locomotion benchmarks;
- large-scale game agents: OpenAI Five for Dota 2 (Berner et al. 2019);
- sim-to-real dexterous manipulation (OpenAI et al. 2019, Rubik's cube);
- cooperative multi-agent benchmarks (MAPPO; Yu et al. 2022);
- RLHF for language models (Ziegler et al. 2019; Stiennon et al. 2020; Ouyang et al. 2022).

Its theoretical status is unusual for such a widely used method. The objective it optimizes is a heuristic surrogate of a surrogate. Its stability owes much to implementation details. Its idealized ancestors (CPI, TRPO, natural policy gradient) carry the guarantees that PPO itself lacks.

**Map of the field.**

```mermaid
flowchart TD
    PG["Policy gradient: REINFORCE 1992, PG theorem 2000"] --> NPG["Natural PG (Kakade 2001)"]
    PG --> CPI["Conservative policy iteration (Kakade–Langford 2002)"]
    CPI --> TRPO["TRPO 2015: KL trust region, monotonic-improvement bound"]
    NPG --> TRPO
    TRPO --> PPO["PPO 2017: clipped surrogate + GAE (2016)"]
    PPO --> SCI["Empirical science: implementation matters (2020), large-scale study (2021), 37 details (2022)"]
    PPO --> VAR["Variants: dual-clip, truly-PPO, PPG, MAPPO, off-policy reuse (GePPO, V-MPO)"]
    PPO --> THEORY["Theory for relatives: NPG / mirror-descent global convergence; neural PPO/TRPO (2019)"]
    PPO --> LLM["RLHF: InstructGPT 2022 (PPO + per-token KL to a reference)"]
    LLM --> CF["Critic-free: ReMax, RLOO, GRPO (2024)"]
    LLM --> OFF["Offline preference optimization: DPO (2023)"]
    CF --> R1["RL for reasoning: DeepSeek-R1, DAPO, Dr. GRPO, GSPO (2025)"]
```

## 2. What is proven, and for what

| Algorithm | Guarantee | Caveat |
|---|---|---|
| Exact CPI / TRPO-MM (exact advantages, max-KL penalty) | Monotonic improvement J(πᵢ₊₁) ≥ J(πᵢ) | Penalty C = 4εγ/(1−γ)² gives impractically small steps |
| TRPO (sampled, average-KL constraint) | Approximate improvement, with a bound in expected TV (Achiam et al. 2017) | Estimation error not controlled |
| Natural PG, tabular softmax | Global optimum at O(1/T) (Agarwal, Kakade, Lee & Mahajan 2021); linear with entropy regularization (Cen et al. 2022) | Exact or well-estimated Q-values |
| Policy mirror descent | Linear convergence with geometrically increasing step sizes (Lan 2022; Xiao 2022) | Tabular or linear function approximation |
| Neural PPO-KL / TRPO (overparameterized two-layer nets) | Global optimum at O(1/√K) (Liu, Cai, Yang & Wang 2019) | KL-penalty variant in an NTK-like regime, not deep PPO-Clip |
| PPO-Clip, tabular or neural with a modified surrogate | Global convergence for a variant whose analysis follows the clipping's hinge-loss structure (Huang et al. 2024) *[uncertain: check the exact assumptions]* | Not the standard implementation with K epochs of Adam |
| Optimistic PPO, linear MDPs | Sublinear regret (Zhong & Zhang 2023) *[uncertain]* | Exploration bonus added; linear-MDP assumption |

**What remains open for the algorithm as used:** no convergence or improvement guarantee for clipped PPO with deep networks, GAE advantages, multiple epochs and minibatch Adam. The clip provably fails to bound the ratio or the KL (Wang, He & Tan 2020). Ilyas et al. (2020) found that, at typical batch sizes, the sampled gradient correlates poorly with the true gradient and the learned value function is a weak baseline. The behaviour of the algorithm diverges from what its conceptual framework predicts.

## 3. The empirical science of PPO

- **Implementation matters** (Engstrom et al. 2020). Code-level optimizations (reward scaling, orthogonal init, learning-rate annealing, value clipping, observation normalization) explain much of PPO's MuJoCo advantage over TRPO. Without them, PPO's clipping alone does not keep the ratio in the band.
- **Large-scale ablation** (Andrychowicz et al. 2021). Over 250 000 agents across five continuous-control tasks and more than 50 design choices. Recommendations include the PPO clipping loss, GAE with λ around 0.9, observation normalization, separate actor and critic networks, and careful initialization of the policy's last layer *(specific recommended values quoted from memory; check the paper)*.
- **Reference details** (Huang et al. 2022). The ICLR blog-track catalogue of 37 details in OpenAI's `ppo2` and the single-file CleanRL implementations made results reproducible across codebases.
- **Representation collapse.** On long non-stationary training, PPO agents can lose feature rank and plasticity, and the trust-region heuristic then breaks down. Moalla et al. (2024) link the collapse to failures of the clip and propose a regularizer *[recent; findings still being replicated]*.

## 4. Variants and refinements

| Variant | Change | Why |
|---|---|---|
| PPO-KL (adaptive β) | KL penalty instead of clip | Explicit divergence control; used in some RLHF pipelines |
| Dual-clip PPO (Ye et al. 2020) | For Â < 0, also cap the objective at c·Â (c ≈ 3) | Bounds the loss from huge ratios on negative-advantage samples when distributed actors produce slightly stale data (Honor of Kings) |
| Truly PPO (Wang, He & Tan 2020) | Negative "rollback" slope outside the band, plus a KL-based trigger | Restoring force; provable ratio/KL control |
| Phasic policy gradient (Cobbe, Hilton, Klimov & Schulman 2021) | Separate policy and auxiliary-value phases, distilling value features into the policy net | Shared-trunk interference; better sample efficiency on Procgen |
| MAPPO / IPPO (Yu et al. 2022; de Witt et al. 2020) | Centralized or independent critics for multiple agents | Strong cooperative-MARL baselines (SMAC, Hanabi) |
| DPPO (Heess et al. 2017) | Distributed PPO-KL | Locomotion in rich environments |
| GePPO (Queeney, Paschalidis & Cassandras 2021) | Reuses several past batches with a generalized clip | Sample efficiency with a policy-improvement bound |
| V-MPO (Song et al. 2020) | EM-style on-policy update with a KL constraint | Strong Atari / DMLab results without clipping |
| IMPALA / APPO (Espeholt et al. 2018) | Asynchronous actors, V-trace off-policy correction | Throughput at scale |

## 5. PPO for language models, and what replaced parts of it

**The RLHF formulation.** A prompt x is the state, the token sequence y is the action (or each token is an action in a token-level MDP), and the reward is

R(x, y) = r_ψ(x, y) − β · Σₜ log [π_θ(yₜ | x, y_<t) / π_ref(yₜ | x, y_<t)],

a learned reward model plus a per-token KL penalty to the supervised reference policy. InstructGPT (Ouyang et al. 2022) trained this with PPO, using a value head initialized from the reward model. "PPO-ptx" mixed in pretraining gradients to limit regressions.

**Pressures on the recipe.**

- **Memory and compute.** Policy, reference, reward model and critic are all resident, each billions of parameters.
- **A poor critic.** Rewards are sparse, arriving only at the end of the sequence, and the critic is a weak baseline.
- **Reward over-optimization.** Gold reward first rises and then falls as KL from the reference grows, with scaling laws in reward-model size (Gao, Schulman & Hilton 2023).

**Critic-free policy-gradient successors.** All of these keep the importance ratio and, in most cases, the clip. They replace the learned V with a sampled baseline.

- **ReMax** (Li et al. 2023): REINFORCE with the reward of the greedy response as the baseline.
- **RLOO** (Ahmadian et al. 2024): sample k responses per prompt and use the leave-one-out mean reward as the baseline. The authors argue PPO's machinery is largely unnecessary in this regime.
- **GRPO** (Shao et al. 2024, DeepSeekMath): group-normalized advantages Âᵢ = (Rᵢ − mean_G R)/std_G R, broadcast to every token, with PPO's clipped ratio and a KL term in the loss rather than in the reward. Used at scale for DeepSeek-R1's reasoning RL (DeepSeek-AI 2025).
- **Corrections to GRPO, 2025** *[fast-moving; claims not yet consolidated]*:
  - Dr. GRPO (Liu et al. 2025) removes the per-response length normalization and the std normalization, which bias the optimization toward longer wrong answers and toward easy or hard prompts.
  - DAPO (Yu et al. 2025) decouples the lower and upper clip ranges ("clip-higher", to resist entropy collapse), adds dynamic sampling of informative prompts and uses a token-level loss.
  - GSPO (Zheng et al. 2025) uses a sequence-level importance ratio, arguing that token-level ratios are noisy and destabilize large mixture-of-experts training.

**Off-policy preference optimization.** DPO (Rafailov et al. 2023) shows that the KL-regularized RLHF objective has a closed-form optimal policy. It fits preferences directly with a classification-style loss, with no sampling and no RL. The ongoing debate is whether on-policy RL (PPO/GRPO family) retains an advantage. Several studies report that it does on harder tasks, but the comparison is setting-dependent.

## 6. Theoretical frontiers

- **A theory of the algorithm as run.** Convergence and improvement guarantees for clipped surrogates with multiple epochs, minibatching, function approximation and estimated advantages.
- **Step-size control without second-order information.** What divergence does the clip implicitly control, and can a first-order method provably match TRPO's guarantees at PPO's cost?
- **Discounting and the "not a gradient" problem.** Practical updates drop the γᵗ state weighting (Nota & Thomas 2020). Which objective do they actually optimize, and when does that matter?
- **Variance of on-policy gradients.** Lower bounds on samples for policy-gradient methods vs off-policy methods, and the role of baselines and control variates beyond V.
- **Language-model RL.** What does group normalization optimize? How should the KL be estimated (token- vs sequence-level, with which estimator)? What explains entropy collapse? What is the effect of training–inference numerical mismatch on the ratio? *[active 2025–26 research; few settled results]*

## 7. Open problems

1. **Sample efficiency.** On-policy PPO discards data after K epochs. Can provably safe reuse of older batches close the gap with off-policy methods (SAC, MuZero-style planning) without losing stability?
2. **Exploration.** PPO's exploration is policy noise plus an entropy bonus. Principled exploration (optimism, posterior sampling) with deep PPO-style updates remains largely heuristic.
3. **Plasticity and non-stationarity.** Long training runs lose trainability. How should trust regions interact with representation learning?
4. **Robustness to reward misspecification.** Over-optimization of learned rewards (Gao et al. 2023) and reward hacking in RL for reasoning. KL to a reference is a blunt instrument.
5. **Multi-agent stability.** Why do independent or centralized-critic PPO variants work so well in cooperative settings, given non-stationarity from other learners?
6. **Credit assignment for long sequences.** Sparse terminal rewards over thousands of tokens. Value models, process rewards and Monte Carlo baselines trade bias and variance differently, and the best choice is unclear.
7. **Reproducibility.** Seed variance and implementation sensitivity make many published improvements hard to confirm (Henderson et al. 2018; Agarwal et al. 2021, "Deep RL at the edge of the statistical precipice").

## 8. References (seminal → modern)

- Williams, R. J. (1992). *Simple statistical gradient-following algorithms for connectionist reinforcement learning.*
- Sutton, R., McAllester, D., Singh, S. & Mansour, Y. (2000). *Policy gradient methods for reinforcement learning with function approximation.*
- Kakade, S. (2001). *A natural policy gradient.*
- Kakade, S. & Langford, J. (2002). *Approximately optimal approximate reinforcement learning.*
- Schulman, J., Levine, S., Moritz, P., Jordan, M. & Abbeel, P. (2015). *Trust region policy optimization.*
- Schulman, J., Moritz, P., Levine, S., Jordan, M. & Abbeel, P. (2016). *High-dimensional continuous control using generalized advantage estimation.*
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A. & Klimov, O. (2017). *Proximal policy optimization algorithms.*
- Achiam, J., Held, D., Tamar, A. & Abbeel, P. (2017). *Constrained policy optimization.*
- Heess, N. et al. (2017). *Emergence of locomotion behaviours in rich environments.*
- Espeholt, L. et al. (2018). *IMPALA: scalable distributed deep-RL with importance weighted actor-learner architectures.*
- Henderson, P. et al. (2018). *Deep reinforcement learning that matters.*
- Berner, C. et al. (2019). *Dota 2 with large scale deep reinforcement learning.*
- Ziegler, D. et al. (2019). *Fine-tuning language models from human preferences.*
- Liu, B., Cai, Q., Yang, Z. & Wang, Z. (2019). *Neural proximal/trust region policy optimization attains globally optimal policy.*
- Engstrom, L. et al. (2020). *Implementation matters in deep policy gradients: a case study on PPO and TRPO.*
- Ilyas, A. et al. (2020). *A closer look at deep policy gradients.*
- Wang, Y., He, H. & Tan, X. (2020). *Truly proximal policy optimization.*
- Ye, D. et al. (2020). *Mastering complex control in MOBA games with deep reinforcement learning.*
- Nota, C. & Thomas, P. (2020). *Is the policy gradient a gradient?*
- Stiennon, N. et al. (2020). *Learning to summarize from human feedback.*
- Andrychowicz, M. et al. (2021). *What matters in on-policy reinforcement learning? A large-scale empirical study.*
- Agarwal, A., Kakade, S., Lee, J. & Mahajan, G. (2021). *On the theory of policy gradient methods: optimality, approximation, and distribution shift.*
- Cobbe, K., Hilton, J., Klimov, O. & Schulman, J. (2021). *Phasic policy gradient.*
- Huang, S. et al. (2022). *The 37 implementation details of proximal policy optimization.* (ICLR blog track.)
- Yu, C. et al. (2022). *The surprising effectiveness of PPO in cooperative multi-agent games.*
- Ouyang, L. et al. (2022). *Training language models to follow instructions with human feedback.*
- Cen, S., Cheng, C., Chen, Y., Wei, Y. & Chi, Y. (2022). *Fast global convergence of natural policy gradient methods with entropy regularization.*
- Gao, L., Schulman, J. & Hilton, J. (2023). *Scaling laws for reward model overoptimization.*
- Rafailov, R. et al. (2023). *Direct preference optimization: your language model is secretly a reward model.*
- Shao, Z. et al. (2024). *DeepSeekMath: pushing the limits of mathematical reasoning in open language models.* (GRPO.)
- Ahmadian, A. et al. (2024). *Back to basics: revisiting REINFORCE-style optimization for learning from human feedback in LLMs.*
- DeepSeek-AI (2025). *DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning.*
- Yu, Q. et al. (2025). *DAPO: an open-source LLM reinforcement learning system at scale.*
- Liu, Z. et al. (2025). *Understanding R1-Zero-like training: a critical perspective.* (Dr. GRPO.)
- Zheng, C. et al. (2025). *Group sequence policy optimization.*

## 9. Links to related problems

- **In this registry (machine learning):**
  - *Reinforcement learning from human feedback (RLHF)*, later in the list: PPO is its classic optimizer (§5).
  - *Generative pre-trained transformer (GPT)* and *Transformer (self-attention)*: the policies in language-model RL.
  - *Multilayer perceptron (backpropagation)*: the policy and value networks for cart-pole and MuJoCo.
  - *Low-rank adaptation (LoRA)*: commonly used to make the RLHF policy and critic trainable within memory limits.
- **In this registry (Game AI ensembles):**
  - *Adversarial game-tree search - minimax to AlphaZero*: self-play RL with search, a different route to game play than model-free PPO.
  - *Team objective FPS - cooperative–competitive multi-agent RL*: where MAPPO/IPPO-style training applies.
- **Neighbouring problems:**
  - Off-policy actor-critic (SAC, TD3) and value-based RL (DQN).
  - Constrained/safe RL (CPO), which reuses the same improvement bounds.
  - Mirror descent and proximal-point methods in optimization.
  - Contextual bandits: single-step RLHF without a critic is close to a bandit problem.
  - Imitation learning (GAIL uses TRPO/PPO as its policy optimizer).

*Uncertainty flags:* the PPO-Clip global-optimality and optimistic-PPO regret results are stated from memory, under assumptions that differ from practice. The specific recommendations attributed to Andrychowicz et al. (2021) should be checked against the paper. The representation-collapse findings and everything in the 2025 GRPO-correction literature are recent and not yet consolidated. Characterizations of DPO-vs-PPO comparisons are deliberately hedged because results depend on task, scale and tuning.
