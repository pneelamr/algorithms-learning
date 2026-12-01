# Hidden Markov models (Baum–Welch) — Level 5: Graduate

> **Example problems:** Part-of-speech tagging, Speech recognition, Gene finding in DNA sequences  ·  **Type:** Probabilistic sequence model — unsupervised training (EM)  ·  **Guarantee:** Forward–backward and Viterbi are exact dynamic programs, O(N²T); Baum–Welch never decreases likelihood but reaches a local optimum only
> **Used for:** Modeling sequences driven by hidden states: scoring (forward), decoding (Viterbi), and learning parameters (Baum–Welch)
> **Level 5 of 6** — graduate: matrix-product and semiring views, Baum–Welch as EM with proof of monotonicity, identifiability, decoding criteria, numerics, edge cases. See sibling files for other levels.

---

## 1. Setup and notation

A (discrete, first-order, homogeneous) HMM is a pair of processes (qₜ, oₜ), t = 1..T, with qₜ ∈ [N] latent and oₜ ∈ [M] observed. It is defined by two conditional-independence assumptions:

- **Markov chain:** q_{t+1} ⊥ (q_{1:t−1}, o_{1:t}) | qₜ, with P(q_{t+1} = j | qₜ = i) = aᵢⱼ.
- **Output independence:** oₜ ⊥ (everything else) | qₜ, with P(oₜ = k | qₜ = j) = bⱼ(k).

Write Dₜ = diag(b₁(oₜ), …, b_N(oₜ)). The likelihood is then a product of matrices:

P(O | λ) = πᵀ D₁ A D₂ A D₃ ⋯ A D_T 𝟏.

The forward vector is the left partial product, αₜᵀ = πᵀD₁AD₂⋯ADₜ, and the backward vector is the right partial product, βₜ = AD_{t+1}⋯AD_T𝟏. Hence, for **every** t,

P(O) = αₜᵀβₜ = Σᵢ αₜ(i)βₜ(i),

which is the basic identity behind γₜ(i) = αₜ(i)βₜ(i)/P(O). Associativity of the matrix product is the whole algorithm: evaluating left-to-right costs O(N²T) instead of the O(T·Nᵀ) path sum.

## 2. Design paradigm: dynamic programming over a chain-structured graphical model

**Semiring view.** Replace (+, ×) by another commutative semiring and the same recursion computes something else:

| Semiring (⊕, ⊗) | Recursion computes |
|---|---|
| (+, ×) | P(O): forward algorithm |
| (max, ×) or (max, +) on logs | max_Q P(O, Q): Viterbi |
| (logsumexp, +) | log P(O), numerically stable forward |
| (min, +) on −log | shortest path in the trellis |
| k-best lists with (merge-top-k, ×) | k-best paths |

Forward–backward is the **sum-product** (belief propagation) algorithm on a chain, and Viterbi is **max-product**. Because a chain is a tree, both are exact. The same view generalizes to CRFs, weighted finite-state transducers (the representation used in classical speech decoders) and CKY parsing.

**Viterbi optimality (proof).** Define δₜ(j) as in Level 4. For any path Q ending in j at time t+1, P(o_{1:t+1}, q_{1:t+1}) = P(o_{1:t}, q_{1:t}) · a_{qₜ j} · bⱼ(o_{t+1}) by the two independences. Maximizing over q_{1:t−1} with qₜ = i fixed gives δₜ(i) a_{ij} bⱼ(o_{t+1}); maximizing over i gives the recursion. Induction on t finishes the proof. ∎

## 3. Baum–Welch is EM

Let λ' be the current parameters. The EM auxiliary function is

Q(λ, λ') = E_{Q ~ P(·|O,λ')}[log P(O, Q | λ)]
 = Σᵢ γ₁(i) log πᵢ + Σ_{t<T} Σ_{i,j} ξₜ(i, j) log aᵢⱼ + Σₜ Σⱼ γₜ(j) log bⱼ(oₜ),

where γ and ξ are computed under λ'. It separates into one **multinomial log-likelihood per simplex** (π, each row of A, each row of B). Maximizing Σₖ nₖ log pₖ subject to Σₖ pₖ = 1 with a Lagrange multiplier gives pₖ = nₖ / Σ nₖ. That is exactly the re-estimation formula: **expected counts, normalized**.

**Monotonicity.** For any λ,

log P(O | λ) − log P(O | λ') = Q(λ, λ') − Q(λ', λ') + KL(P(Q | O, λ') ‖ P(Q | O, λ)) ≥ Q(λ, λ') − Q(λ', λ').

Taking λ = argmax Q(·, λ') makes the right-hand side ≥ 0. ∎

Historically, Baum, Petrie, Soules & Weiss (1970) proved this for HMMs, and Baum (1972) proved the growth-transform inequality behind it, years before Dempster, Laird & Rubin (1977) stated EM in general.

**Convergence.** Wu (1983): if the likelihood is continuous and the Q-maximization is well defined, every limit point of EM is a stationary point of the likelihood. It may be a saddle, and it is not necessarily a maximum.

- The local rate is **linear**, governed by the largest eigenvalue of the "fraction of missing information" matrix I_complete⁻¹ I_missing.
- When states are hard to tell apart from the observations (overlapping emissions), that fraction is near 1 and Baum–Welch crawls.

**Symmetric fixed point.** If all rows of B are equal and A, π are permutation-invariant, then γₜ(i) is the same for every i. The update preserves the symmetry, so the states never differentiate. Initialization must break symmetry: random, or seeded from a supervised or clustered model.

## 4. Statistical properties

- **Identifiability.** Parameters are identifiable at most up to a permutation of state labels (**label switching**). Petrie (1969) gave conditions for finite-alphabet HMMs. Allman, Matias & Rhodes (2009) used Kruskal's theorem on three-way arrays to prove generic identifiability of many latent-structure models, including HMMs, from the joint law of a few consecutive observations.
- **Consistency and asymptotic normality of the MLE:**
  - Baum & Petrie (1966): finite state and finite alphabet.
  - Leroux (1992): consistency for general emissions.
  - Bickel, Ritov & Rydén (1998): asymptotic normality.
- **Bias of Viterbi training** (hard EM / segmental k-means; Juang & Rabiner 1990). Replacing γ, ξ by the single Viterbi path is faster and often converges in fewer iterations. It optimizes max_Q P(O, Q), not P(O), so its fixed points are biased estimates of λ, much as k-means is biased relative to GMM-EM.

## 5. Decoding: which "best"?

- **Viterbi** returns argmax_Q P(Q | O), the Bayes decision under **0/1 loss on the whole sequence**.
- **Posterior (marginal) decoding** returns q̂ₜ = argmaxᵢ γₜ(i), the Bayes decision under **Hamming loss** (number of wrong positions). It can output a path of **probability zero**: if a_{ij} = 0 but i and j are the per-position argmaxes at t and t+1, the path is impossible. Constrained variants, such as MEA decoding (maximum expected accuracy) over valid paths, fix this.
- **On the Level 3 toy** both give N V V. In POS tagging the two usually give similar accuracy *(an empirical observation, not a theorem)*; in gene finding, a valid gene structure matters, so Viterbi is standard.

## 6. Edge cases and practical issues

- **Underflow.** P(O) decays like e^{−cT}; e.g. 0.1¹⁰⁰⁰ = 10⁻¹⁰⁰⁰ is far below the smallest double (~4.9 × 10⁻³²⁴). Use Rabiner scaling (normalizers cₜ, log P = Σ log cₜ) or log-space with log-sum-exp. Viterbi in log space needs no scaling at all.
- **Zero counts and unseen symbols.** The MLE assigns probability 0 to any word not seen with a tag. Remedies:
  - MAP-EM with Dirichlet priors, i.e. add (α − 1) pseudo-counts in the M-step;
  - suffix or character models for unknown words (TnT uses suffix tries);
  - an explicit UNK symbol.
- **Multiple sequences.** Sum expected counts over sequences before normalizing; π is estimated from the first positions only, so it needs many sequences.
- **Long sequences.** Storing α for posteriors costs O(NT) memory. **Checkpointing** stores α every √T steps and recomputes segments, giving O(N√T) memory for about 2× time. The recursion can also be run in a divide-and-conquer way, with O(N log T) memory for O(N²T log T) time.
- **Continuous emissions.** For Gaussian or GMM emissions, the M-step becomes γ-weighted means and covariances, the same formulas as GMM-EM with responsibilities replaced by γ. Floor the variances to avoid collapse.
- **Higher order.** A trigram tagger (state depends on the two previous tags) is a first-order HMM on pair states: N² states and O(N³T) time. Smoothing across orders, by deleted interpolation, is essential (Brants 2000).
- **Duration.** Self-loops imply geometric state durations, P(d) = a_ii^{d−1}(1 − a_ii). Phonemes and exons aren't geometric, so explicit-duration **hidden semi-Markov models** are used, at roughly O(N²TD) cost in the straightforward implementation (D = maximum duration).
- **Topology constraints.** Structural zeros persist under EM (Level 4), so left-to-right models, profile HMMs and gene-structure grammars are imposed through the initial zero pattern.

## 7. Complexity derivation and speedups

- Each step is a vector–matrix product α_{t}ᵀA (N² multiply-adds) followed by a diagonal scaling (N). Over T steps that's **Θ(N²T)**. Backward costs the same. The E-step accumulators add O(N²T) for ξ and O(NT) for γ.
- **Sparse A** gives O(nnz(A) · T).
- **Structured A** helps further. If transitions depend on a distance between states, max-product reduces to a distance transform in O(NT) (Felzenszwalb, Huttenlocher & Kleinberg 2003).
- **Beam pruning** keeps only the states with δ within a threshold of the best. It is inexact, and is the workhorse of large-vocabulary speech decoding.
- **Lower bound.** Backurs & Tzamos (2017) show that an O(T · N^{2−ε}) Viterbi for general A (when T is comparable to N) would give faster algorithms for problems believed hard, such as all-pairs shortest paths. So the quadratic dependence is essentially optimal in the worst case *(see Level 6 for the precise conditions)*.

## 8. State diagram of the Level 3 model

```mermaid
stateDiagram-v2
    [*] --> N: π = 0.7
    [*] --> V: π = 0.3
    N --> N: 0.2
    N --> V: 0.8
    V --> N: 0.5
    V --> V: 0.5
    note right of N
        emits fish 0.5, can 0.3, swim 0.2
    end note
    note right of V
        emits fish 0.2, can 0.5, swim 0.3
    end note
```

## 9. Annotated pseudocode: scaled Baum–Welch with a Dirichlet prior

```
BAUM-WELCH-MAP(sequences 𝒪, N, M, prior pseudo-counts κ_π, κ_A, κ_B ≥ 0, tol, maxit):
    λ ← random init with every row a perturbed uniform  # break symmetry; respect structural zeros
    prevL ← −∞
    for it = 1..maxit:
        Cπ ← κ_π;  CA ← κ_A;  CB ← κ_B               # prior counts act as smoothing (MAP-EM)
        L ← 0
        for O in 𝒪:                                   # E-step, O(N²T) per sequence
            α̂, c ← scaled forward(O, λ)               # c_t = Σ_j α̃_t(j); α̂_t sums to 1
            β̂    ← scaled backward(O, λ, c)           # β̂_t = β_t / ∏_{s>t} c_s
            γ_t(i)   = α̂_t(i) β̂_t(i)                  # sums to 1 over i for each t
            ξ_t(i,j) = α̂_t(i) a_ij b_j(o_{t+1}) β̂_{t+1}(j) / c_{t+1}
            Cπ += γ_1;  CA += Σ_{t<T} ξ_t;  CB[:, o_t] += γ_t for each t
            L  += Σ_t log c_t                         # = log P(O | λ)
        λ ← row-normalize(Cπ, CA, CB)                 # M-step: argmax of Q(·, λ) + log prior
        if L − prevL < tol · |L|: break               # monotone up to the prior term
        prevL ← L
    return λ
```

*Invariants.* Σᵢ α̂ₜ(i) = 1 for every t. Σᵢ γₜ(i) = 1 and Σⱼ ξₜ(i, j) = γₜ(i) (a useful unit test). The objective log P(O | λ) + log p(λ) is non-decreasing.

## 10. Synthesis

Hidden Markov models are the simplest latent-variable models with sequential structure. Their inference problems are exactly solvable because the model's graph is a chain, which makes forward, backward and Viterbi the same dynamic program over different semirings at Θ(N²T). Their learning problem is non-convex: Baum–Welch is EM with closed-form multinomial M-steps, monotone, symmetry-sensitive and label-switching, converging linearly to a stationary point. In practice the hard parts are numerical (scaling), statistical (sparse counts, identifiability, initialization) and modelling-related (one-step memory, output independence, geometric durations). Those limitations motivated semi-Markov, discriminative (CRF) and neural successors.
