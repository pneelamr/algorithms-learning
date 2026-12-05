# Proximal policy optimization (PPO) — Level 5: Graduate

> **Example problems:** Balancing a cart-pole (control), Playing Atari and other video games, Fine-tuning language models with RLHF  ·  **Type:** Reinforcement learning — policy gradient (actor-critic)  ·  **Guarantee:** No global-optimum guarantee; the clipped surrogate keeps each update close to the old policy, a heuristic stand-in for TRPO's monotonic-improvement bound; O(N·T) samples per iteration
> **Used for:** Stable, simple policy-gradient training for control, games and fine-tuning language models
> **Level 5 of 6** — graduate: performance-difference lemma, TRPO's improvement bound, case analysis of the clipped objective, GAE bias–variance, paradigm, edge cases, implementation details. See sibling files for other levels.

---

## 1. Setup and notation

MDP M = (S, A, P, r, γ, ρ₀) with γ ∈ [0, 1). For a stochastic policy π:

- J(π) = E_τ[Σₜ γᵗ r(sₜ, aₜ)], with s₀ ∼ ρ₀, aₜ ∼ π(·|sₜ), sₜ₊₁ ∼ P(·|sₜ, aₜ).
- V^π(s), Q^π(s, a) and A^π = Q^π − V^π, so E_{a∼π(·|s)}[A^π(s, a)] = 0.
- The normalized discounted state-visitation distribution d^π(s) = (1 − γ) Σₜ γᵗ Pr(sₜ = s | π).
- For the parameterized policy π_θ, the per-sample ratio is rₜ(θ) = π_θ(aₜ|sₜ) / π_θ_old(aₜ|sₜ).

Cart-pole has |A| = 2 and a softmax policy, so π_θ(right|s) = σ(f_θ(s)) for a network output f_θ.

## 2. Performance-difference lemma and the local surrogate

**Lemma (Kakade & Langford 2002).** For any two policies π, π′:

J(π′) − J(π) = (1/(1−γ)) · E_{s∼d^{π′}, a∼π′}[A^π(s, a)].

*Proof.* Since E[r(sₜ, aₜ) + γV^π(sₜ₊₁) | sₜ, aₜ] = Q^π(sₜ, aₜ), along trajectories of π′

E_{τ∼π′}[Σₜ γᵗ A^π(sₜ, aₜ)] = E_{τ∼π′}[Σₜ γᵗ (rₜ + γV^π(sₜ₊₁) − V^π(sₜ))] = J(π′) − E_{s₀∼ρ₀}[V^π(s₀)] = J(π′) − J(π),

because the V^π terms telescope. Rewriting the sum over time as an expectation over d^{π′} gives the stated form. ∎

The difficulty is that d^{π′} depends on the policy we haven't run yet. Replace it with d^π and importance-weight the actions:

L_π(π′) = J(π) + (1/(1−γ)) · E_{s∼d^π, a∼π}[ (π′(a|s)/π(a|s)) · A^π(s, a) ].

At π′ = π, L_π(π) = J(π) and ∇_θ L_{π_θ_old}(π_θ)|_{θ=θ_old} = ∇_θ J(θ_old). The surrogate is a **first-order model** of J that can be evaluated for many π′ using only data from π. This is L^CPI from Level 4 up to the constant J(π) and the 1/(1−γ) factor.

## 3. How wrong the surrogate can be: TRPO's bound

**Theorem (Schulman et al. 2015, Thm. 1).** Let α = max_s D_TV(π(·|s), π′(·|s)) and ε = max_{s,a} |A^π(s, a)|. Then

J(π′) ≥ L_π(π′) − (4εγ / (1−γ)²) · α².

Using D_TV(p, q)² ≤ D_KL(p ‖ q) gives J(π′) ≥ L_π(π′) − C · max_s D_KL(π(·|s) ‖ π′(·|s)), with C = 4εγ/(1−γ)².

**Monotonic improvement by minorization–maximization.** Define Mᵢ(π) = L_{πᵢ}(π) − C · D_KL^max(πᵢ, π). Then J(π) ≥ Mᵢ(π) for every π, and J(πᵢ) = Mᵢ(πᵢ). Choosing πᵢ₊₁ = argmax Mᵢ gives

J(πᵢ₊₁) ≥ Mᵢ(πᵢ₊₁) ≥ Mᵢ(πᵢ) = J(πᵢ).

**An average-case version (Achiam, Held, Tamar & Abbeel 2017).** With ε^{π′} = max_s |E_{a∼π′}[A^π(s, a)]|,

J(π′) − J(π) ≥ (1/(1−γ)) · E_{s∼d^π, a∼π′}[ A^π(s, a) − (2γε^{π′}/(1−γ)) · D_TV(π′ ‖ π)[s] ].

The penalty now involves the **expected** divergence over states visited by π, which is the quantity practical algorithms actually measure.

**From the bound to algorithms.** The theory-sanctioned penalty C is enormous (for cart-pole with γ = 0.99, the factor 1/(1−γ)² is 10⁴), so it yields tiny steps. Practical methods instead:

| Method | Step | Solver |
|---|---|---|
| Natural policy gradient (Kakade 2001) | θ ← θ + η F⁻¹g, with F the Fisher matrix of π_θ | conjugate gradient |
| TRPO (Schulman et al. 2015) | max L s.t. E_{s∼d^π}[D_KL(π_old ‖ π_θ)[s]] ≤ δ | CG on F, then backtracking line search |
| PPO-KL (Schulman et al. 2017) | max L − β·Ê[KL], with β adapted toward a target KL | minibatch SGD / Adam |
| PPO-Clip (Schulman et al. 2017) | max L^CLIP, no explicit divergence | minibatch SGD / Adam |

Only the exact, tabular MM scheme inherits monotonic improvement. TRPO with sample estimates and a KL budget δ has no formal guarantee. PPO-Clip doesn't bound any divergence at all (§4).

## 4. The clipped objective, case by case

Per sample, with advantage estimate Â and ratio r:

ℓ(r, Â) = min( r·Â, clip(r, 1−ε, 1+ε)·Â ).

Because Â is a scalar, the min factors:

- **Â > 0:** ℓ = Â · min(r, 1+ε).
- **Â < 0:** ℓ = Â · max(r, 1−ε).

So the gradient is

∇_θ ℓ = Â · r · ∇_θ log π_θ(a|s) · 𝟙[ (Â > 0 ∧ r < 1+ε) ∨ (Â < 0 ∧ r > 1−ε) ].

**Properties.**

1. **Lower bound on the unclipped surrogate.** ℓ ≤ r·Â pointwise, with equality on the active set. So L^CLIP ≤ L^CPI. It is *not* a lower bound on J(π_θ) − J(π_old): it bounds an estimate, not the true objective.
2. **One-sided flattening.** A sample stops contributing gradient only after it has moved **in the direction its advantage asks for** by more than ε. Moves in the wrong direction (Â > 0 with r < 1−ε, or Â < 0 with r > 1+ε) remain fully active and are pulled back.
3. **No restoring force for overshoot.** Once Â > 0 and r > 1+ε, the gradient is zero, not negative. If other samples drag the shared parameters further, nothing pushes r back. This is why ratios routinely exceed the band (Level 3: r = 1.36 with ε = 0.2).
4. **Only the sampled action is clipped.** For |A| > 2, probability mass can move freely among unsampled actions. The constraint is on π_θ(aₜ|sₜ) for the batch's (sₜ, aₜ) pairs, not on D_KL(π_old ‖ π_θ)[s].
5. **First step = policy gradient.** At θ = θ_old all r = 1, every sample is active, and ∇L^CLIP = Ê[Â ∇ log π_θ].

**Per-sample regimes during the K epochs:**

```mermaid
stateDiagram-v2
    [*] --> Active: r = 1 at the start of the iteration
    Active --> FlatGood: Â > 0 and r rises above 1 + ε
    Active --> FlatBad: Â < 0 and r falls below 1 − ε
    FlatGood --> Active: other updates push r back below 1 + ε
    FlatBad --> Active: other updates push r back above 1 − ε
    Active --> Active: r drifts the wrong way, gradient stays on and pulls back
    FlatGood --> [*]: end of K epochs
    FlatBad --> [*]: end of K epochs
    Active --> [*]: end of K epochs
```

**Role of ε.** It bounds the incentive, not the outcome. With fixed K, minibatch size M and learning rate, smaller ε shrinks the region where gradients flow, so the realized per-iteration KL typically scales with ε. That is an empirical regularity, not a theorem. Wang, He & Tan (2020) prove that clipping fails to bound the ratio in general and propose a "rollback" slope beyond the band.

## 5. Advantage estimation: GAE

Define the k-step advantage estimators

Â⁽ᵏ⁾ₜ = Σ_{l=0}^{k−1} γˡ rₜ₊ₗ + γᵏ V(sₜ₊ₖ) − V(sₜ) = Σ_{l=0}^{k−1} γˡ δₜ₊ₗ,

where δₜ = rₜ + γV(sₜ₊₁) − V(sₜ). The sum telescopes. GAE is their exponential average:

Â^{GAE(γ,λ)}ₜ = (1−λ) Σ_{k≥1} λ^{k−1} Â⁽ᵏ⁾ₜ = Σ_{l≥0} (γλ)ˡ δₜ₊ₗ.

**Bias–variance (Schulman, Moritz, Levine, Jordan & Abbeel 2016).**

- If V = V^π, then E[δₜ | sₜ, aₜ] = A^π(sₜ, aₜ), so Â^{GAE(γ,λ)} is unbiased for the γ-discounted advantage for **every** λ.
- With λ = 1, Âₜ = Σ γˡ rₜ₊ₗ − V(sₜ) is unbiased for **any** V, since a state-only baseline doesn't bias the policy gradient.
- For an approximate V, the bias is a (γλ)-weighted sum of value errors along the trajectory, while variance grows with the effective horizon 1/(1 − γλ). For γ = 0.99, λ = 0.95, that horizon is about 16.8 steps, against 100 for λ = 1.

**γ is itself a bias.** Optimizing the γ-discounted objective while dropping the γᵗ state weighting (as nearly every implementation does) means the update isn't the gradient of any objective in general (Nota & Thomas 2020). It works in practice; it's a known gap in the theory.

## 6. Design paradigm

PPO is **approximate policy iteration with a proximal regularizer**, solved by stochastic first-order optimization:

- **Evaluation:** fit V_φ by regression on λ-returns (approximate policy evaluation).
- **Improvement:** take a few epochs of ascent on a surrogate that is accurate only near π_old (a trust-region / proximal-point step).

The KL-penalized form is a **mirror-descent** step in policy space: π_{k+1}(·|s) ∝ π_k(·|s) · exp(η Q^{π_k}(s, ·)) solves max_π E[⟨Q, π⟩] − (1/η)KL(π ‖ π_k) exactly in the tabular case. Mirror-descent policy optimization (Tomar et al. 2022) makes this view explicit. In the tabular softmax setting, natural policy gradient converges to the global optimum at rate O(1/T) (Agarwal, Kakade, Lee & Mahajan 2021), and linearly with entropy regularization (Cen et al. 2022). These results apply to idealized relatives of PPO, not to clipped PPO with neural networks and sampled advantages.

## 7. Edge cases

- **Termination vs truncation.** If an episode ends because of a time limit, bootstrap with V(s_T). Treating it as terminal teaches V a false zero and biases every advantage near the limit. Gymnasium (from Gym 0.26 on) returns separate `terminated` and `truncated` flags for this reason.
- **Advantage normalization.** Per-minibatch standardization changes the effective step size and, because ℓ depends on sign(Â), shifting by the mean changes which samples are active. Guard the division with a small constant (e.g. 1e-8) for tiny or constant batches.
- **Bounded continuous actions.** A Gaussian policy whose samples are clipped by the environment computes log π for the *unclipped* action: the gradient is biased at the bounds. Alternatives are tanh squashing with the change-of-variables correction, or a Beta policy (Chou, Maturana & Scherer 2017).
- **Stale or mismatched log-probs.** The ratio must be 1 at the start of each iteration. Dropout, nondeterministic kernels, or using different code for sampling and training (common in LLM RLHF) breaks that and silently shifts the clip band.
- **Entropy collapse.** Without an entropy bonus, discrete policies can become nearly deterministic early; exploration then stops and r becomes hypersensitive for low-probability actions.
- **Sparse or deceptive rewards.** PPO explores only through policy noise. Hard-exploration tasks (e.g. Montezuma's Revenge) need intrinsic rewards or demonstrations.
- **Shared actor–critic trunk.** The value loss and the policy loss compete for features, and reward scale changes the balance through c₁. Separate networks are the usual default for continuous control.
- **Recurrent policies.** Minibatches must contain whole sequences, and the stored hidden states become stale after the first epoch.

## 8. Practical optimizations (the "implementation details")

Engstrom et al. (2020) showed that much of PPO's advantage over TRPO in their MuJoCo experiments came from code-level choices rather than the clipping itself. Huang et al. (2022) catalogue 37 such details from the reference implementation. The most consequential ones:

| Detail | Typical setting | Effect |
|---|---|---|
| Vectorized environments | N parallel copies, one batched forward pass | Throughput; decorrelated samples |
| Orthogonal init | gain √2 for hidden layers, 0.01 for the policy head, 1 for the value head | Near-uniform initial policy, stable early updates |
| Adam ε | 1e-5 (vs the 1e-8 default) | Damps steps for rarely updated parameters |
| Learning-rate annealing | linear to 0 | Smaller late updates |
| Global gradient-norm clipping | 0.5 | Caps rare huge gradients |
| Observation normalization | running mean/std, then clip to [−10, 10] | Scale-free inputs (continuous control) |
| Reward scaling | divide by a running std of the discounted return | Keeps value targets O(1) |
| Value clipping | V_old + clip(V − V_old, ±ε) inside a max of two losses | In ppo2; large studies find it neutral or harmful |
| KL early stopping | stop the epochs once the approximate KL exceeds a target (≈0.01–0.05) | Hard cap on drift, which the clip alone lacks |

The cheap KL estimate used for early stopping is Ê[(r − 1) − log r]. It is non-negative for every sample and unbiased for D_KL(π_old ‖ π_θ) under on-policy samples.

## 9. Complexity derivation

Let E be the total number of environment steps, N·T the batch size, K the number of epochs, M the minibatch size and P the number of network parameters (so one forward+backward pass costs about C_net = Θ(P) per sample for an MLP).

- **Iterations:** I = E / (N·T).
- **Gradient steps per iteration:** K·N·T / M, each costing Θ(M·P). That is Θ(K·N·T·P) per iteration and **Θ(K·E·P) in total**.
- **Rollout:** Θ(E·(C_env + P)) for one forward pass per step.
- **GAE:** Θ(N·T) per iteration, which is negligible.
- **Memory:** Θ(N·T·(dim S + const)) for the buffer, plus Θ(P) for parameters and Θ(P) for Adam's two moment buffers.

For RLHF on a language model, a "step" is a token and P is billions. Memory is dominated by the four models usually resident: policy, frozen reference, reward model and value model. That cost is what motivated critic-free variants (Level 6).

## 10. Annotated pseudocode

```
PPO-Clip with GAE, KL early stopping and the standard details
  N envs, horizon T, epochs K, minibatch M, clip ε, γ, λ, c₁, c₂, lr, target_kl

initialize θ (orthogonal), φ; Adam(eps = 1e-5)
for iteration i = 1..I:
    lrᵢ ← lr · (1 − (i−1)/I)                          # linear annealing
    # ---- rollout: on-policy data with the frozen behaviour policy ----
    for t = 0..T−1 (all N envs in lockstep):
        sₜ ← normalize(obs)                            # running mean/std, clip to [−10, 10]
        aₜ ∼ π_θ(·|sₜ);  ℓpₜ ← log π_θ(aₜ|sₜ);  vₜ ← V_φ(sₜ)
        obs, rₜ, termₜ, truncₜ ← env.step(aₜ)
        r̃ₜ ← rₜ / std(running discounted return)       # reward scaling
        if truncₜ: r̃ₜ ← r̃ₜ + γ · V_φ(final obs)         # bootstrap a time-limit cut-off
    v_T ← V_φ(normalize(obs))
    # ---- GAE, backward in time: O(N·T) ----
    A ← 0
    for t = T−1..0:
        nonterm ← 1 − (termₜ or truncₜ)                # stop at any episode boundary
        δ ← r̃ₜ + γ · nonterm · vₜ₊₁ − vₜ
        A ← δ + γλ · nonterm · A;   Âₜ ← A
    Rₜ ← Âₜ + vₜ                                       # λ-return targets for the critic
    # ---- K epochs of minibatch ascent on the clipped surrogate ----
    for epoch = 1..K:
        for each shuffled minibatch B of size M:
            Â_B ← (Â_B − mean) / (std + 1e-8)
            logr ← log π_θ(a|s) − ℓp;   r ← exp(logr)
            L_clip ← mean(min(r·Â_B, clip(r, 1−ε, 1+ε)·Â_B))     # flat outside the band, §4
            L_V ← mean((V_φ(s) − R)²)
            H ← mean entropy of π_θ(·|s)
            loss ← −L_clip + c₁·L_V − c₂·H
            g ← ∇loss;  rescale g if ‖g‖ > 0.5;  Adam step with lrᵢ
        if mean((r − 1) − logr) > target_kl: break      # approximate KL(π_old ‖ π_θ)
```

## 11. One iteration as data flow

```mermaid
flowchart LR
    A["π_θ_old acts in N envs for T steps"] --> B["Buffer: s, a, log π_old, V, r, flags"]
    B --> C["GAE backward pass: δ, Â, returns R"]
    C --> D["Minibatch: ratio r = exp(log π_θ − log π_old)"]
    D --> E{"Sample active? Â > 0 with r < 1+ε, or Â < 0 with r > 1−ε"}
    E -- yes --> F["Gradient Â·r·∇log π_θ"]
    E -- no --> G["Zero policy gradient for this sample"]
    F --> H["Adam step on −L_clip + c₁·L_V − c₂·H"]
    G --> H
    H --> I{"Approximate KL > target, or K epochs done?"}
    I -- no --> D
    I -- yes --> A
```

## 12. Synthesis

PPO keeps the structure the theory recommends (approximate policy iteration with a step-size control derived from the performance-difference lemma) and drops everything that is expensive: second-order solves, hard constraints, exact advantages. What remains is a pessimistic, one-sided clip on importance ratios, which removes the incentive to over-exploit a local surrogate but enforces no bound. GAE trades bias for variance through λ. The method's reliability in practice comes from that combination plus a set of engineering choices (normalization, initialization, annealing, early stopping) that matter about as much as the objective. No monotonic-improvement or global-convergence guarantee is known for the algorithm as practiced. The guarantees that do exist belong to its idealized relatives: exact conservative policy iteration, natural policy gradient and mirror descent.
