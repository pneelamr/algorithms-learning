# Reinforcement learning from human feedback (RLHF) — Level 5: Graduate

> **Example problems:** Making a chatbot helpful and harmless (InstructGPT), Summarization tuned to human judgments, Teaching a simulated robot a backflip from comparisons  ·  **Type:** Reinforcement learning — preference-based reward learning  ·  **Guarantee:** No global-optimum guarantee; a Bradley–Terry reward model fit by logistic loss, then KL-regularized policy optimization (usually PPO); over-optimizing the learned reward is a known failure (Gao et al. 2023)
> **Used for:** Aligning a model's behavior with human preferences when the goal is hard to write down as a reward
> **Level 5 of 6** — graduate: preference models and identifiability, the Gibbs-variational solution of the KL-regularized objective, DPO, KL gradients and estimators, over-optimization, edge cases, numerics. See sibling files for other levels.

---

## 1. Setup and notation

- Prompts x ∼ D; responses y ∈ 𝒴 (finite token strings up to length T_max). A policy π(y | x) factorizes autoregressively: π(y | x) = Πₜ π(yₜ | sₜ) with sₜ = (x, y<ₜ).
- π_ref is the SFT policy. **Assume** supp π(·|x) ⊆ supp π_ref(·|x) wherever a KL to π_ref is finite.
- Preference data 𝒟 = {(xᵢ, y_wᵢ, y_lᵢ)}, i = 1..n, drawn from an unknown preference probability p*(y ≻ y' | x).
- r: 𝒳 × 𝒴 → ℝ is a reward; β > 0 is the KL coefficient; σ is the logistic function.

## 2. Preference models

**Bradley–Terry (BT).** p(y ≻ y' | x) = σ(r(x, y) − r(x, y')). Equivalent random-utility form: a labeler's utility is r(x, y) + ε_y with i.i.d. standard Gumbel noise ε, and they pick the larger utility. The difference of two Gumbels is logistic, which gives σ.

**Plackett–Luce (PL).** For a ranking τ of K responses, p(τ | x) = Π_{k=1}^{K} exp(r(x, y_τ(k))) / Σ_{j≥k} exp(r(x, y_τ(j))). Its pairwise marginals are BT. InstructGPT instead treats all C(K, 2) pairs as BT terms in one batch element. That is a composite likelihood, not the PL likelihood, but it shares the same population optimum under a correctly specified BT/PL model.

**Identifiability.** The likelihood depends on r only through differences r(x, y) − r(x, y'), so r is identified up to an additive **function of x** and only on responses connected by comparisons. Two consequences:

- Normalization is a convention. InstructGPT shifts the RM so that demonstrations score 0.
- Across prompts, reward levels are **not** comparable. This matters for any method that mixes rewards from different prompts in one baseline (RLOO and GRPO avoid it by comparing within a prompt).

**MLE existence and concavity.** With per-item scores (the Level 3 toy), the BT log-likelihood is concave, and a finite maximizer exists **iff** the directed "who-beat-whom" graph is strongly connected (Zermelo 1929; Ford 1957). Otherwise some score runs off to ±∞. With linear rewards r_θ(x, y) = θᵀφ(x, y), the negative log-likelihood is a logistic regression on feature differences φ(x, y_w) − φ(x, y_l), so it is convex in θ. Zhu, Jordan & Jiao (2023) bound the estimation error in the data-covariance norm at roughly O(√(d/n)) and show that a **pessimistic** policy (one that maximizes a lower confidence bound on reward) has provably small suboptimality, while the greedy plug-in policy can fail when the data cover the optimal response poorly. *The exact rate statement involves curvature constants of σ that depend on the norm bound on θ; this is a summary.* With neural reward models, none of this convexity survives.

**Misspecification.** Real preferences can be intransitive (no r exists), heterogeneous (a mixture of labelers with different r), or depend on context the labeler sees but the model doesn't. BT then returns *some* scalar fit, a projection of the preference data onto the class of transitive scores. Siththaranjan et al. (2023) show that with hidden context the fitted BT reward behaves like a **Borda count** over the hidden types rather than an average of their utilities.

## 3. The KL-regularized objective has a closed form

For a fixed prompt x, define F(π) = E_{y∼π}[r(x, y)] − β KL(π ‖ π_ref).

**Proposition (Gibbs variational principle).** Let Z(x) = Σ_y π_ref(y | x) exp(r(x, y)/β) and π*(y | x) = π_ref(y | x) exp(r(x, y)/β) / Z(x). Then for every π with supp π ⊆ supp π_ref,

F(π) = β log Z(x) − β KL(π ‖ π*).

*Proof.* Substitute r = β log(π*/π_ref) + β log Z:
E_π[r] − β E_π[log(π/π_ref)] = β E_π[log(π*/π_ref) − log(π/π_ref)] + β log Z = β log Z − β E_π[log(π/π*)]. ∎

**Corollaries.**

1. π* is the **unique** maximizer, and max F = β log Z(x), the soft-max value.
2. **First-order condition:** r(x, y) − β log(π*(y|x)/π_ref(y|x)) = β log Z(x) for every y in the support. Every response has the same KL-penalized reward. This is Level 3's balance check (all four answers scored 1.583 = ln 4.872).
3. **Support preservation:** π_ref(y | x) = 0 ⇒ π*(y | x) = 0. RLHF reweights; it can't create behaviour that π_ref never produces (in exact arithmetic).
4. **Limits:** β → ∞ gives π* → π_ref; β → 0 gives π* → uniform over argmax_{y ∈ supp π_ref} r(x, y). Small β is a licence to exploit every error of r.
5. **Bayesian view:** π* ∝ π_ref · e^{r/β} is a product of experts, a Bayesian posterior with prior π_ref and "likelihood" e^{r/β} (Korbak, Perez & Buckley 2022 make this "RL with KL penalties is Bayesian inference" argument).

## 4. Reward–policy duality and DPO

Corollary 2 inverts: r(x, y) = β log(π*(y|x)/π_ref(y|x)) + β log Z(x). Substituting into BT, the intractable Z(x) **cancels** in the difference:

p(y_w ≻ y_l | x) = σ( β log(π*(y_w|x)/π_ref(y_w|x)) − β log(π*(y_l|x)/π_ref(y_l|x)) ).

**Direct preference optimization** (Rafailov et al. 2023) fits π_θ by maximum likelihood under this parameterization:

L_DPO(θ) = −E_𝒟 [ log σ( β [log(π_θ(y_w|x)/π_ref(y_w|x)) − log(π_θ(y_l|x)/π_ref(y_l|x))] ) ].

Write r̂_θ(x, y) = β log(π_θ(y|x)/π_ref(y|x)), the "implicit reward". Then

∇_θ L_DPO = −β E_𝒟 [ σ(r̂_θ(y_l) − r̂_θ(y_w)) · (∇ log π_θ(y_w|x) − ∇ log π_θ(y_l|x)) ],

which raises the chosen response's log-probability and lowers the rejected one's, weighted by how wrong the implicit reward currently is.

**When the two coincide, and when they don't.** In the population limit, with a policy class rich enough to represent π*, DPO and RLHF-with-exact-RL share the optimum. With finite data they differ:

- DPO is **offline**: it only sees y in 𝒟 and never samples from π_θ.
- Its loss constrains π_θ only on 𝒟. Mass can move to responses outside 𝒟 in ways the KL term never penalizes, because DPO never computes that KL.
- Azar et al. (2023) argue that when an observed preference is deterministic (one response always wins), the BT parameterization implies an infinite reward gap, so DPO's optimum drives π_θ(y_l) → 0 whatever β is. Their **IPO** loss replaces log σ with a squared loss on the log-ratio gap, targeting a finite margin 1/(2β). *That analysis is for the idealized setting; how often it bites in practice is debated.*

## 5. Policy gradients with a KL term

**Chain rule.** For autoregressive policies,

KL(π_θ(·|x) ‖ π_ref(·|x)) = E_{y∼π_θ} Σₜ log(π_θ(yₜ|sₜ)/π_ref(yₜ|sₜ)) = E_{y∼π_θ} Σₜ KL(π_θ(·|sₜ) ‖ π_ref(·|sₜ)).

So the per-token shaped reward of Level 4 sums exactly to the sequence objective.

**Unbiasedness of "KL as reward".** With ℓ(y) = log(π_θ(y)/π_ref(y)),

∇_θ E_{π_θ}[ℓ] = E_{π_θ}[ℓ · ∇ log π_θ] + E_{π_θ}[∇ ℓ] = E_{π_θ}[ℓ · ∇ log π_θ],

because E_{π_θ}[∇ log π_θ] = 0. Treating the sampled log-ratio as a (negative) reward in REINFORCE or PPO is therefore an unbiased estimate of the KL gradient. The gradient doesn't need to flow through ℓ.

**KL estimators.** With ρ = π_ref(y)/π_θ(y) and y ∼ π_θ (Schulman's 2020 note on approximating KL):

| Name | Estimator | Unbiased for KL? | Sign |
|---|---|---|---|
| k1 | −log ρ | yes | can be negative |
| k2 | ½ (log ρ)² | no (low bias when ρ ≈ 1) | ≥ 0 |
| k3 | (ρ − 1) − log ρ | yes | ≥ 0, lower variance |

PPO-style RLHF puts k1 in the reward. GRPO (Shao et al. 2024) instead adds k3 per token **to the loss**. *Several 2025 analyses point out that differentiating an estimator placed in the loss does not in general give the gradient of the reverse KL, so the "same" β can mean different regularization in different codebases. Treat cross-paper β comparisons with care.*

**Adaptive β.** Ziegler et al. (2019) hold KL near a target with a proportional controller: eₜ = clip((KLₜ − KL_target)/KL_target, −0.2, 0.2), βₜ₊₁ = βₜ(1 + K_β eₜ), with K_β = 0.1.

## 6. Reward over-optimization

Let R* be the true ("gold") reward and r_φ the proxy. Optimizing r_φ raises E[r_φ] monotonically, while E[R*] eventually falls: Goodhart's law. Following Manheim & Garrabrant's taxonomy, Gao et al. (2023) separate:

- **regressional** Goodhart: noise in r_φ gets selected along with signal;
- **extremal** Goodhart: the policy leaves the RM's training distribution, where the proxy–gold relation breaks;
- **causal** Goodhart: the proxy rewards a correlate (such as length) that doesn't cause quality.

They used a 6B "gold" RM to label data for proxy RMs of 3M–3B parameters and fit, with d = √KL(π ‖ π_init):

R_BoN(d) = d(α_BoN − β_BoN d),  R_RL(d) = d(α_RL − β_RL log d),

with coefficients that vary smoothly (roughly logarithmically) in proxy-RM size. For best-of-n sampling, KL_BoN = log n − (n − 1)/n (Stiennon et al. 2020, App. G.3). *Beirami et al. (2024) show that this expression is an upper bound on the true KL rather than an identity in general.* Two further findings: RL "spends" far more KL than best-of-n for the same gold gain, and in their setup the KL penalty acted like **early stopping**: it changed where training ended on the gold-vs-KL frontier, not the frontier itself.

## 7. Edge cases

- **Length bias.** RMs trained on human preferences often reward length. Singhal et al. (2023) find that a large share of RLHF's measured reward gain on some datasets comes from longer outputs. Common fixes: length-normalized or length-penalized rewards, and length-controlled evaluation.
- **Sycophancy.** Preference data reward agreeing with the user. Sharma et al. (2023) document this across assistants trained with human feedback.
- **Truncation and EOS.** A response cut off at T_max has no natural end. Common practice gives a fixed penalty instead of the RM score to responses without EOS, otherwise the policy learns that truncated text scores well.
- **Reward scale drift.** PPO's stability depends on reward scale. Implementations whiten rewards or advantages per batch and clip value updates; shifting r by c(x) changes nothing in theory but changes the value function's job in practice.
- **Ties and noise.** Ties are usually dropped (InstructGPT did). Label noise caps achievable RM accuracy near inter-annotator agreement (about 73% in InstructGPT).
- **Distribution shift of the RM.** The RM is trained on π_ref's outputs; as π_θ moves, it is evaluated off-distribution. Iterated ("online") RLHF collects fresh comparisons on the current policy (Bai et al. 2022a).
- **Alignment tax.** RLHF can lower benchmark performance. InstructGPT's pretraining-gradient mix (γ = 27.8) recovered most regressions, which raising β alone (up to 100× its default) did not.
- **Diversity collapse.** Exponential tilting with small β concentrates mass; Kirk et al. (2023) measure lower output diversity after RLHF than after SFT.

## 8. Practical optimizations and complexity

- **Memory.** Four networks (policy, reference, reward, value) are resident. Standard tricks: LoRA adapters on a frozen base, so the reference is the base with adapters disabled; a value head sharing the policy trunk; reference log-probs precomputed per batch; ZeRO-style sharding.
- **Rollouts dominate wall-clock.** Autoregressive decoding of B × T tokens is latency-bound. Systems run a dedicated inference engine for generation and sync weights to it. Asynchronous, slightly off-policy updates trade staleness for throughput; the PPO ratio and clip then do double duty.
- **Critic-free baselines.** Replace V_ψ with a per-prompt Monte Carlo baseline: k samples per prompt, baseline = the mean reward of the others (RLOO) or group-normalized rewards (GRPO). This removes one network and the value-fitting bias, at the cost of k× more samples per prompt.
- **Rejection sampling / best-of-n distillation.** Sample n, keep the RM's top choice, and fine-tune on it. Llama 2 used it in its early RLHF rounds and then ran PPO on top. It is cheap and stable, and its KL is bounded by log n − (n−1)/n.

**Complexity.** Let P be the parameters per network, B the prompts per batch, T the response length, E the PPO epochs and k the samples per prompt (k = 1 for PPO). One iteration costs about

2P · BkT (generation) + 3 · 2P · BkT (reference, reward and value forward passes) + E · 6P · BkT · 2 (policy and value forward + backward)

= O(E · P · B · k · T) FLOPs, plus the T-step sequential latency of decoding and the O(T²) attention term per sequence. Human labels cost O(M) comparisons, and since one ranking of K responses yields C(K, 2) pairs, the RM sees O(M) pairs for O(M/K²) human rankings (cheaper per pair, but correlated).

## 9. One RLHF-PPO iteration

```mermaid
flowchart LR
    P["Prompts x"] --> G["Policy π_θ generates y (sampling, T steps)"]
    G --> REF["Reference π_ref: log-probs of y"]
    G --> RM["Reward model r_φ(x, y)"]
    G --> V["Value V_ψ(s_t)"]
    REF --> SH["Shaped reward: -β·k1 per token, plus r_φ at EOS"]
    RM --> SH
    SH --> ADV["GAE advantages, whitened"]
    V --> ADV
    ADV --> UPD["PPO clipped update of θ, value regression for ψ"]
    UPD --> KL["Measure KL; adapt β toward the target"]
    KL --> G
```

## 10. Annotated pseudocode

```
RLHF_PPO_iteration(π_θ, V_ψ, π_ref, r_φ, prompts X, β, KL_target, ε = 0.2, λ = 0.95, γ = 1):
    # --- rollout (no gradients) ---
    Y ← [sample y ∼ π_θ(·|x) for x in X]               # temperature 1; stop at EOS or T_max
    for each (x, y):
        logp     ← log π_θ(y_t | s_t) for all t         # saved as "old" log-probs for the PPO ratio
        logp_ref ← log π_ref(y_t | s_t) for all t
        score    ← r_φ(x, y) if y ends with EOS else PENALTY    # truncation guard
        R_t      ← −β (logp_t − logp_ref_t)             # k1: unbiased per-token KL (§5)
        R_T      ← R_T + score                          # sparse sequence reward at the end
        V_t      ← V_ψ(s_t)
        A_t      ← GAE(R, V, γ, λ);  G_t ← A_t + V_t    # returns for the value target
    A ← whiten(A over the batch)                        # scale-free advantages
    # --- optimization ---
    for epoch in 1..E:
        for minibatch in shuffle(all (s_t, y_t, A_t, G_t, logp_t)):
            ratio ← exp(log π_θ(y_t | s_t) − logp_t)    # equals 1 at the first step (§ PPO entry)
            L_π   ← −mean(min(ratio·A_t, clip(ratio, 1−ε, 1+ε)·A_t))
            L_V   ← mean((V_ψ(s_t) − G_t)²)            # often value-clipped as well
            step on L_π + c_V · L_V   (+ γ_ptx · pretraining NLL, if PPO-ptx)
    # --- KL control (Ziegler et al. 2019) ---
    KL ← mean over batch of Σ_t (logp_t − logp_ref_t)
    e  ← clip((KL − KL_target)/KL_target, −0.2, 0.2);  β ← β(1 + 0.1·e)
    return π_θ, V_ψ, β
```

## 11. Synthesis

RLHF is two estimation problems joined by one closed form. The reward model is a Bradley–Terry (logistic) fit to pairwise choices, identified only up to a per-prompt constant and only as good as the preference data's consistency. The policy step targets the Gibbs distribution π* ∝ π_ref · e^{r/β}, reached in practice by sampled policy gradients (PPO, or critic-free variants) because the partition function is intractable. Substituting that closed form back into the preference likelihood removes the RL loop entirely (DPO), which is exact in the idealized limit but behaves differently with finite, offline data. Everything hard about RLHF in practice comes from the gap between the proxy reward and what people want: length, flattery, off-distribution exploitation, and the averaging of genuinely different preferences into one scalar.
