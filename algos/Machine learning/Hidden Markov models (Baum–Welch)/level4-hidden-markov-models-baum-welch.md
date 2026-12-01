# Hidden Markov models (Baum–Welch) — Level 4: Undergraduate CS

> **Example problems:** Part-of-speech tagging, Speech recognition, Gene finding in DNA sequences  ·  **Type:** Probabilistic sequence model — unsupervised training (EM)  ·  **Guarantee:** Forward–backward and Viterbi are exact dynamic programs, O(N²T); Baum–Welch never decreases likelihood but reaches a local optimum only
> **Used for:** Modeling sequences driven by hidden states: scoring (forward), decoding (Viterbi), and learning parameters (Baum–Welch)
> **Level 4 of 6** — undergrad: the three problems, forward/backward/Viterbi/Baum–Welch recursions, scaled pseudocode, Big-O, correctness intuition, Python, mermaid. See sibling files for other levels.

---

## Problem statement

An HMM with N hidden states and an alphabet of M symbols is λ = (π, A, B):

- π ∈ ℝᴺ, πᵢ = P(q₁ = i) — initial distribution
- A ∈ ℝᴺˣᴺ, aᵢⱼ = P(q_{t+1} = j | q_t = i) — transition matrix (rows sum to 1)
- B ∈ ℝᴺˣᴹ, bⱼ(k) = P(o_t = k | q_t = j) — emission matrix (rows sum to 1)

For an observation sequence O = o₁ … o_T and a state path Q = q₁ … q_T, the joint probability factorizes:

P(O, Q | λ) = π_{q₁} b_{q₁}(o₁) · ∏_{t=2..T} a_{q_{t−1} q_t} b_{q_t}(o_t).

Rabiner's (1989) three canonical problems:

1. **Evaluation:** compute P(O | λ) = Σ_Q P(O, Q | λ). Solved exactly by the **forward algorithm**.
2. **Decoding:** compute Q* = argmax_Q P(Q | O, λ). Solved exactly by **Viterbi**. (Per-position posteriors P(q_t = i | O) come from **forward–backward**.)
3. **Learning:** find λ maximizing P(O | λ) when the states are unobserved. **Baum–Welch** (EM) finds a local maximum.

In part-of-speech tagging, states = tags and symbols = words. If a hand-tagged corpus exists, problem 3 is trivial: the maximum-likelihood estimates are normalized counts. Baum–Welch is for when the tags are missing.

## The recursions

**Forward.** αₜ(i) = P(o₁ … oₜ, qₜ = i):

α₁(i) = πᵢ bᵢ(o₁),  α_{t+1}(j) = [Σᵢ αₜ(i) aᵢⱼ] · bⱼ(o_{t+1}),  P(O) = Σᵢ α_T(i).

**Backward.** βₜ(i) = P(o_{t+1} … o_T | qₜ = i):

β_T(i) = 1,  βₜ(i) = Σⱼ aᵢⱼ bⱼ(o_{t+1}) β_{t+1}(j).

**Posteriors.** γₜ(i) = P(qₜ = i | O) = αₜ(i)βₜ(i) / P(O), and
ξₜ(i, j) = P(qₜ = i, q_{t+1} = j | O) = αₜ(i) aᵢⱼ bⱼ(o_{t+1}) β_{t+1}(j) / P(O).

**Viterbi.** δₜ(j) = max over q₁ … q_{t−1} of P(q₁ … q_{t−1}, qₜ = j, o₁ … oₜ):

δ₁(i) = πᵢ bᵢ(o₁),  δ_{t+1}(j) = maxᵢ [δₜ(i) aᵢⱼ] · bⱼ(o_{t+1}),  with backpointer ψ_{t+1}(j) = argmaxᵢ δₜ(i) aᵢⱼ.

**Baum–Welch re-estimation** (expected counts ÷ expected opportunities):

π̂ᵢ = γ₁(i),  âᵢⱼ = Σ_{t<T} ξₜ(i, j) / Σ_{t<T} γₜ(i),  b̂ⱼ(k) = Σ_{t: oₜ = k} γₜ(j) / Σₜ γₜ(j).

With several training sequences, sum the numerators and denominators over all of them.

## Pseudocode

Probabilities shrink geometrically with T, so real implementations **scale**: normalize α at each step and keep the normalizers cₜ. Then log P(O) = Σₜ log cₜ, and the same cₜ rescale β.

```
FORWARD-BACKWARD(O, π, A, B):                  # scaled (Rabiner 1989)
    α̃₁(i) ← πᵢ bᵢ(o₁);  c₁ ← Σᵢ α̃₁(i);  α̂₁ ← α̃₁ / c₁
    for t = 2..T:
        α̃ₜ(j) ← (Σᵢ α̂_{t−1}(i) aᵢⱼ) · bⱼ(oₜ)
        cₜ ← Σⱼ α̃ₜ(j);  α̂ₜ ← α̃ₜ / cₜ
    β̂_T(i) ← 1
    for t = T−1 down to 1:
        β̂ₜ(i) ← Σⱼ aᵢⱼ bⱼ(o_{t+1}) β̂_{t+1}(j) / c_{t+1}
    γₜ(i)    ← α̂ₜ(i) β̂ₜ(i)
    ξₜ(i,j)  ← α̂ₜ(i) aᵢⱼ bⱼ(o_{t+1}) β̂_{t+1}(j) / c_{t+1}
    return γ, ξ, log P(O) = Σₜ log cₜ

VITERBI(O, π, A, B):                           # log space: sums instead of products
    δ₁(i) ← log πᵢ + log bᵢ(o₁)
    for t = 2..T, each j:
        ψₜ(j) ← argmaxᵢ [δ_{t−1}(i) + log aᵢⱼ]
        δₜ(j) ← δ_{t−1}(ψₜ(j)) + log a_{ψₜ(j) j} + log bⱼ(oₜ)
    q_T ← argmaxᵢ δ_T(i)
    for t = T down to 2:  q_{t−1} ← ψₜ(qₜ)
    return q₁ … q_T

BAUM-WELCH(corpus of sequences, N, M, tol):
    initialize π, A, B randomly (rows normalized; never all-equal rows)
    repeat:
        zero the accumulators for π, A, B; L ← 0
        for each sequence O:                   # E-step
            γ, ξ, logP ← FORWARD-BACKWARD(O, π, A, B);  L ← L + logP
            add γ₁ to π-counts; Σₜ ξₜ to A-counts; γₜ to B-counts at symbol oₜ
        normalize each count row to sum to 1   # M-step
    until L improved by less than tol
    return π, A, B
```

## Complexity

| Operation | Time | Space |
|---|---|---|
| Forward (scoring only) | O(N²T) | O(N) if α isn't stored |
| Forward–backward (posteriors) | O(N²T) | O(NT) |
| Viterbi | O(N²T) | O(NT) for backpointers |
| Brute-force enumeration | O(T·Nᵀ) | O(T) |
| Baum–Welch, per iteration | O(N²T + NT) = O(N²T) summed over the corpus | O(NT + N² + NM) |
| Supervised training (counting) | O(T) | O(N² + NM) |

The N² comes from the "for every j, sum over every i" step. With a sparse transition matrix it becomes O(|nonzero aᵢⱼ| · T). The number of Baum–Welch iterations isn't bounded in advance; tens to hundreds is typical.

## Correctness intuition

- **Forward/backward are exact.** By the Markov property, o_{t+1}, q_{t+1}, … depend on the past only through qₜ. So every path prefix ending in state i at time t can be summed into a single number αₜ(i) without losing anything.
- **Viterbi is exact.** The maximum distributes over the same factorization (optimal substructure). If the best full path passes through state j at time t, its prefix must be a best path to (t, j); otherwise swapping in the better prefix would beat it.
- **Baum–Welch is monotone.** It is EM: the E-step computes expected state and transition counts under the current model, and the M-step maximizes the expected complete-data log-likelihood, whose solution is the normalized counts above. Each iteration satisfies P(O | λ_new) ≥ P(O | λ_old) (Baum et al. 1970; proof at Level 5). It converges to a local maximum or saddle point, not necessarily the global one.
- **Structural zeros persist.** If aᵢⱼ = 0 initially, every ξₜ(i, j) = 0, so âᵢⱼ stays 0. This is how left-to-right speech models keep their shape during training.

**Check against Level 3.** α_T = (0.0167, 0.03045), so P(O) = 0.04715; Viterbi gives N V V with joint probability 0.021; γ for "swim" is (0.354, 0.646); one Baum–Welch step raises P(O) to 0.0862.

## In Python (pure, no libraries)

```python
import math

states = ["N", "V"]
start = {"N": 0.7, "V": 0.3}
trans = {"N": {"N": 0.2, "V": 0.8}, "V": {"N": 0.5, "V": 0.5}}
emit = {"N": {"fish": 0.5, "can": 0.3, "swim": 0.2},
        "V": {"fish": 0.2, "can": 0.5, "swim": 0.3}}

def forward_scaled(obs):
    """Return scaled alphas, scale factors c_t, and log P(obs)."""
    alphas, cs = [], []
    a = {s: start[s] * emit[s][obs[0]] for s in states}
    for t, o in enumerate(obs):
        if t > 0:
            prev = alphas[-1]
            a = {j: sum(prev[i] * trans[i][j] for i in states) * emit[j][o] for j in states}
        c = sum(a.values())
        alphas.append({s: a[s] / c for s in states})
        cs.append(c)
    return alphas, cs, sum(math.log(c) for c in cs)

def viterbi(obs):
    """Most likely tag sequence, computed in log space (no underflow)."""
    lg = math.log
    d = {s: lg(start[s]) + lg(emit[s][obs[0]]) for s in states}
    back = []
    for o in obs[1:]:
        ptr, nd = {}, {}
        for j in states:
            i = max(states, key=lambda i: d[i] + lg(trans[i][j]))
            ptr[j], nd[j] = i, d[i] + lg(trans[i][j]) + lg(emit[j][o])
        back.append(ptr)
        d = nd
    last = max(states, key=d.get)
    path = [last]
    for ptr in reversed(back):
        path.append(ptr[path[-1]])
    return path[::-1], math.exp(d[last])

obs = ["fish", "can", "swim"]
_, _, logp = forward_scaled(obs)
print(round(math.exp(logp), 5))   # 0.04715
print(viterbi(obs))               # (['N', 'V', 'V'], 0.021) up to float rounding
```

Library implementations exist: **hmmlearn** (`CategoricalHMM` for discrete symbols, `GaussianHMM` and `GMMHMM` for continuous ones) and NLTK's `HiddenMarkovModelTrainer`, which offers both supervised counting and unsupervised Baum–Welch training. Check their current docs for exact class names, which have changed across versions.

## Control flow (Baum–Welch)

```mermaid
flowchart TD
    A["Corpus of observation sequences; choose N states"] --> B["Initialize π, A, B randomly (break symmetry)"]
    B --> C["For each sequence: scaled forward pass → α̂, c_t"]
    C --> D["Backward pass with the same c_t → β̂"]
    D --> E["Posteriors γ_t(i) and ξ_t(i,j); accumulate expected counts"]
    E --> F["M-step: normalize counts → new π, A, B"]
    F --> G{"log-likelihood gain < tol or max iterations?"}
    G -- no --> C
    G -- yes --> H["Return λ; decode new sequences with Viterbi"]
```

## Guarantees

- **Forward, backward, Viterbi:** exact, deterministic, O(N²T).
- **Baum–Welch:** likelihood never decreases; converges to a stationary point that depends on the initialization. No approximation guarantee for the global maximum likelihood.
- **Identifiability:** at best up to a relabelling of the states. The learned "state 3" has no built-in meaning.
- **Accuracy in practice (POS tagging):** supervised second-order HMM taggers such as TnT (Brants 2000) reach about 96.7% per-token accuracy on the Penn Treebank Wall Street Journal corpus. Purely unsupervised Baum–Welch is much worse when its states are mapped to gold tags (Level 6).

## Where it sits

- **Naive Bayes** (earlier in this list) is the one-position special case: a generative classifier P(class) · P(features | class). An HMM chains such classifiers together with transition probabilities.
- **EM for Gaussian mixture models** (next in the list) is the same EM template applied to i.i.d. data. Baum–Welch is EM where the hidden variables form a Markov chain, and Gaussian emissions per state give the classic GMM-HMM of speech recognition.
- **k-means** relates to the GMM the way **Viterbi training** (hard assignments, then counting) relates to Baum–Welch.
- **Logistic regression** relates to Naive Bayes the way a **conditional random field** relates to an HMM: the discriminative counterpart that later displaced HMMs for tagging.

## One-line summary

An HMM explains a sequence through a hidden Markov chain. Forward–backward and Viterbi answer scoring and decoding exactly in O(N²T) by dynamic programming, and Baum–Welch learns the parameters by EM, using soft counts from forward–backward, with monotone likelihood but only a local optimum.
