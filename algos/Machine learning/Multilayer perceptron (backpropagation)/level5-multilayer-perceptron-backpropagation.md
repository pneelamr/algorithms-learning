# Multilayer perceptron (backpropagation) — Level 5: Graduate

> **Example problems:** XOR (non-linearly separable classification), Handwritten digit recognition (MNIST), Tabular regression  ·  **Type:** Supervised — neural network  ·  **Guarantee:** Universal approximator with one hidden layer (Cybenko 1989, Hornik 1991); training is non-convex, so gradient descent finds local minima / saddle points only
> **Used for:** Learning nonlinear functions from data with stacked layers trained by gradient descent
> **Level 5 of 6** — graduate: backprop as reverse-mode AD, universal approximation and depth separation, landscape and SGD convergence, signal propagation and initialization, generalization, edge cases, numerics. See sibling files for other levels.

---

## 1. Setup and notation

An L-layer MLP is the composition f_θ = g ∘ T_L ∘ φ ∘ T_{L−1} ∘ … ∘ φ ∘ T_1 with affine maps T_l(a) = W⁽ˡ⁾a + b⁽ˡ⁾ and elementwise φ. Write z⁽ˡ⁾ = T_l(a⁽ˡ⁻¹⁾), a⁽ˡ⁾ = φ(z⁽ˡ⁾), D⁽ˡ⁾ = diag(φ′(z⁽ˡ⁾)), and P for the parameter count. The training objective is J(θ) = (1/n) Σᵢ ℓ(f_θ(xᵢ), yᵢ) + R(θ). For one example, Jacobians compose:

∂ℓ/∂z⁽ˡ⁾ = ∂ℓ/∂z⁽ᴸ⁾ · ∂z⁽ᴸ⁾/∂z⁽ᴸ⁻¹⁾ ⋯ ∂z⁽ˡ⁺¹⁾/∂z⁽ˡ⁾, with ∂z⁽ᵏ⁺¹⁾/∂z⁽ᵏ⁾ = W⁽ᵏ⁺¹⁾D⁽ᵏ⁾.

## 2. Backpropagation is reverse-mode automatic differentiation

**Associativity is the whole trick.** The gradient is a row vector times a chain of d_k × d_{k−1} Jacobians. Multiplying **left to right** (from the scalar loss) keeps every intermediate a vector: δ⁽ˡ⁾ᵀ = δ⁽ˡ⁺¹⁾ᵀW⁽ˡ⁺¹⁾D⁽ˡ⁾. Each step is a matrix–vector product of cost Θ(d_l d_{l+1}). Multiplying **right to left** (forward mode) propagates a d_l × P tangent matrix, which costs Θ(P) times more. For a scalar loss of P inputs, reverse mode wins by a factor of P.

**Cheap gradient principle.** For any function computed by a straight-line program with cost C(f), reverse mode computes the full gradient in O(C(f)) time. Baur & Strassen (1983) proved a constant of 3 for multiplicative complexity, and Griewank's operation-count model gives a constant of about 3–5 (*the exact constant depends on the cost model*). The price is **memory**: reverse mode must store (or recompute) every intermediate of the forward pass, which is Θ(Σₗ d_l) per example for an MLP.

**Derivation of the MLP recursion.** δ⁽ˡ⁾ := (∂ℓ/∂z⁽ˡ⁾)ᵀ = D⁽ˡ⁾W⁽ˡ⁺¹⁾ᵀδ⁽ˡ⁺¹⁾. Since z⁽ˡ⁾ᵢ = Σⱼ Wᵢⱼ⁽ˡ⁾aⱼ⁽ˡ⁻¹⁾ + bᵢ⁽ˡ⁾, we get ∂ℓ/∂Wᵢⱼ⁽ˡ⁾ = δᵢ⁽ˡ⁾aⱼ⁽ˡ⁻¹⁾. That is, ∇_{W⁽ˡ⁾}ℓ = δ⁽ˡ⁾a⁽ˡ⁻¹⁾ᵀ.

**Canonical-link cancellation.** For an exponential-family output with its canonical link (sigmoid/Bernoulli, softmax/categorical, identity/Gaussian) and negative log-likelihood loss, ∂ℓ/∂z⁽ᴸ⁾ = ŷ − y. Pairing a sigmoid output with *squared* error instead gives δ⁽ᴸ⁾ = (ŷ − y)σ′(z⁽ᴸ⁾). That term vanishes when the unit is saturated and **confidently wrong**, which is the classic reason cross-entropy trains faster.

**History.** Reverse-mode AD dates to Linnainmaa (1970). Werbos (1974) applied it to neural networks in his thesis, and Rumelhart, Hinton & Williams (1986) made it the standard training method. (Priority is debated; see Level 6.)

## 3. Expressiveness

**Universal approximation (width).** Let K ⊂ ℝᵈ be compact.

- *Cybenko (1989):* for continuous sigmoidal φ, finite sums Σⱼ cⱼφ(wⱼᵀx + bⱼ) are dense in C(K).
- *Proof idea:* if the closure of the span were a proper closed subspace, Hahn–Banach and Riesz would give a nonzero signed measure μ with ∫φ(wᵀx + b) dμ = 0 for all (w, b). Sending ‖w‖ → ∞ turns φ into half-space indicators, so μ annihilates every half-space. Fourier/Radon uniqueness then forces μ = 0, a contradiction.
- *Extensions:* Hornik, Stinchcombe & White (1989) cover squashing functions and Hornik (1991) any bounded nonconstant φ. Leshno, Lin, Pinkus & Schocken (1993) give the definitive answer: density holds **iff φ is not a polynomial** (for locally bounded, piecewise-continuous φ), so ReLU qualifies.

**Rates.** Density says nothing about size. Barron (1993) shows that if f has finite Fourier moment C_f = ∫‖ω‖·|f̂(ω)| dω, then m sigmoidal units achieve squared L²(μ) error ≤ (2rC_f)²/m on a ball of radius r. The rate is dimension-free, but C_f can grow with d. For generic Lipschitz or Sobolev targets, approximation needs a number of units exponential in d/smoothness (the curse of dimensionality is not escaped in general).

**Depth separation.**

- Telgarsky (2016): there are functions computed by ReLU nets of depth Θ(k³) and constant width that any net of depth O(k) can approximate only with Ω(2ᵏ) units. Composing a "tent" map with itself creates exponentially many oscillations.
- Eldan & Shamir (2016): a radial function computable by a polynomial-width 3-layer net requires width exponential in d for 2-layer nets.

Depth buys compositional efficiency, not new expressible functions.

**XOR in this language.** A single affine threshold cannot realize XOR (Minsky & Papert 1969). Two hidden units suffice, and so does one hidden unit plus direct input→output connections. In general, d-bit **parity** is computed by a depth-2 threshold network with d hidden units (one per count threshold). Parity is also the canonical example where *learning* with gradient methods is hard even though *representing* it is easy (Level 6).

## 4. Optimization landscape

**Symmetries.**

- Permuting the d_l hidden units of a layer leaves f_θ unchanged, giving ∏ₗ d_l! equivalent copies of every minimum.
- Odd activations (tanh) add sign flips (2^{d_l} per layer).
- ReLU adds positive rescaling: (W⁽ˡ⁾, W⁽ˡ⁺¹⁾) → (αW⁽ˡ⁾, W⁽ˡ⁺¹⁾/α).

The sets of global minima are therefore unions of non-isolated manifolds, and J cannot be convex unless it is constant on their convex hull. Symmetric initialization is a fixed point of the permutation action: if two hidden units have identical incoming and outgoing weights, their gradients are identical forever. Level 3's all-zero start is the extreme case, with ∇J = 0 exactly.

**Critical points.**

- Deep **linear** networks with squared loss have no spurious local minima; every local minimum is global (Baldi & Hornik 1989 for one hidden layer, Kawaguchi 2016 in general). Saddles remain.
- **Nonlinear** networks do have spurious local minima, even two-layer ReLU nets fitting a planted teacher (Safran & Shamir 2018).
- High-dimensional landscapes are dominated by saddles rather than bad minima (Dauphin et al. 2014; *empirical and heuristic*).
- **Training is NP-hard in the worst case:** fitting a 3-node threshold network is NP-complete (Blum & Rivest 1992).

**XOR, concretely.** For the 2-2-1 sigmoid XOR network with squared error, Hamey (1998) argues that there are no strict local minima: apparent traps are plateaus or saddle regions (*claim as I recall it; the cross-entropy case may differ in details*). Level 3's stuck run fits that picture. Between steps 1000 and 40,000 the loss falls monotonically toward ln 2 / 2 = 0.34657 (0.35571 → 0.34670), the weight norm grows slowly (15.2 → 24.8) and ‖∇J‖ decays like 1/t (3.7·10⁻³ → 5.8·10⁻⁵). It is a valley sloping off to infinity, not an isolated minimum. In practice it is indistinguishable from being stuck.

**What SGD guarantees.** Assume J is β-smooth, bounded below by J*, and the stochastic gradients are unbiased with variance ≤ σ². Then SGD with constant η ≈ min(1/β, √(2(J(θ₀) − J*)/(βσ²T))) satisfies

min_{t<T} E‖∇J(θ_t)‖² = O(√(β(J(θ₀) − J*)σ² / T) + β(J(θ₀) − J*)/T) (Ghadimi & Lan 2013).

That is convergence to approximate **stationarity**, not to a minimum. With small random perturbations, (S)GD escapes strict saddles in polynomial time (Ge, Huang, Jin & Yuan 2015; Jin et al. 2017). Real networks are only locally smooth: ReLU kinks and growing weights violate a global β.

## 5. Signal propagation and initialization

Unrolling the recursion gives δ⁽ˡ⁾ = D⁽ˡ⁾W⁽ˡ⁺¹⁾ᵀD⁽ˡ⁺¹⁾ ⋯ W⁽ᴸ⁾ᵀδ⁽ᴸ⁾, so ‖δ⁽ˡ⁾‖ behaves like a product of L − l random-ish matrix norms. For sigmoid φ′ ≤ 1/4, so with ‖W‖ ≲ 4 gradients shrink geometrically with depth (**vanishing gradients**, Hochreiter 1991; Bengio, Simard & Frasconi 1994). With large weights they explode.

**Variance-preserving initialization.** Take i.i.d. zero-mean weights with variance s². Then Var(zᵢ⁽ˡ⁾) = d_{l−1}·s²·E[(a⁽ˡ⁻¹⁾)²].

- Keeping the forward variance constant needs s² = 1/d_{l−1} for (near-)linear φ: **LeCun init**.
- Glorot & Bengio (2010) compromise between forward and backward passes with s² = 2/(d_{l−1} + d_l).
- For ReLU, E[a²] = ½Var(z), so s² = 2/d_{l−1}: **He init** (He, Zhang, Ren & Sun 2015).

Mean-field analyses (Poole et al. 2016; Schoenholz et al. 2017) sharpen this to "initialize at the edge of chaos". Normalization layers (batch norm, Ioffe & Szegedy 2015; layer norm, Ba, Kiros & Hinton 2016) and residual connections (He et al. 2016) make deep MLPs trainable far beyond what initialization alone allows.

## 6. Generalization

- **Capacity.** For piecewise-linear networks with W parameters and L layers, the VC dimension is Θ(W·L·log W) (Bartlett, Harvey, Liaw & Mehrabian 2019). For sigmoid networks the best upper bound is polynomial: O(W²k²) with k units (Karpinski & Macintyre 1997).
- **Size of weights over number of weights.** Bartlett (1998) showed that margin-based fat-shattering bounds depend on weight norms, not on the parameter count. Modern spectrally normalized margin bounds follow that line (Bartlett, Foster & Telgarsky 2017; Neyshabur, Bhojanapalli & Srebro 2018).
- **The puzzle.** Overparameterized nets fit random labels perfectly yet generalize on real labels (Zhang, Bengio, Hardt, Recht & Vinyals 2017), so uniform capacity bounds are vacuous in practice. Explanations focus on implicit regularization by the optimizer (Level 6).
- **Explicit regularizers:**
  - L2 weight decay, which is MAP estimation under a Gaussian prior. With Adam, decoupled weight decay (AdamW) is not equivalent to L2; see Loshchilov & Hutter (2019).
  - Early stopping, which behaves like L2 for linear least squares.
  - Dropout (Srivastava et al. 2014).
  - Data augmentation, which is what made MNIST error rates fall below 1% with plain MLPs.

## 7. Edge cases

- **Symmetric or zero initialization.** No symmetry breaking means hidden units stay clones.
- **Dead ReLUs.** A unit whose pre-activation is negative on every input gets zero gradient forever. Causes are a large learning rate or a bad bias. Mitigations: leaky ReLU, smaller η, careful init.
- **Saturation.** Sigmoid/tanh units with |z| ≫ 1 have φ′ ≈ 0. Standardize inputs and use cross-entropy, not MSE, on sigmoid outputs.
- **Numerically stable losses.** Compute the loss from logits: log σ(z) = −softplus(−z), and use log-sum-exp for softmax. Never take log(sigmoid(z)) for large |z|.
- **Learning rate.** With η above ≈ 2/λ_max(∇²J), full-batch GD is locally unstable along the top Hessian direction. Training often self-stabilizes near that "edge of stability" (Cohen et al. 2021).
- **Ill-scaled inputs.** Unstandardized features create an ill-conditioned Hessian, which means slow training and a stretched loss valley.
- **Leakage.** Fit scalers, early stopping and hyperparameters on training/validation data only.
- **Tabular quirks.** Heavy-tailed or categorical features and uninformative inputs hurt MLPs much more than trees (Grinsztajn, Oyallon & Varoquaux 2022).

## 8. Practical optimizations

- **Vectorize.** Each layer is one GEMM per pass, so batch for hardware throughput. Use mixed precision with loss scaling (Micikevicius et al. 2018).
- **Optimizers.**
  - Momentum (Polyak 1964) and Nesterov acceleration.
  - Adam (Kingma & Ba 2015), which uses per-coordinate second-moment scaling.
  - AdamW.
  - Second-order approximations: K-FAC (Martens & Grosse 2015) and Shampoo (Gupta, Koren & Singer 2018).
- **Schedules.** Linear warmup, then cosine or step decay. Clip gradients by norm to tame exploding updates (Pascanu, Mikolov & Bengio 2013).
- **Memory.** Activation storage dominates for deep or wide nets. Gradient checkpointing stores O(√L) layer activations and recomputes the rest, costing about one extra forward pass (Chen, Xu, Zhang & Guestrin 2016; binomial checkpointing goes back to Griewank 1992).
- **Second-order information.** Hessian-vector products cost O(P) via forward-over-reverse AD (Pearlmutter 1994). They enable Newton–CG and curvature diagnostics without forming the P × P Hessian.

## 9. Complexity derivation

For a batch of B examples, layer l costs:

- **Forward:** Z⁽ˡ⁾ = W⁽ˡ⁾A⁽ˡ⁻¹⁾, which is B·d_l·d_{l−1} multiply-adds.
- **Backward:** ∇W⁽ˡ⁾ = Δ⁽ˡ⁾A⁽ˡ⁻¹⁾ᵀ and Δ⁽ˡ⁻¹⁾ = (W⁽ˡ⁾ᵀΔ⁽ˡ⁾) ⊙ φ′, which is 2·B·d_l·d_{l−1}.
- **Elementwise work:** O(B·d_l).

Summed over layers, one training step costs ≈ 3·B·P multiply-adds, and one epoch costs 3nP. Memory is P (weights) + P (gradients) + kP for optimizer state (k = 2 for Adam) + B·Σₗ d_l for cached activations (or ≈ B·√L·max d_l with checkpointing). The number of steps to reach a target loss has no general bound: it depends on conditioning, width, data and the schedule.

## 10. Forward and backward as one computation graph

```mermaid
flowchart LR
    X["x = a0"] --> Z1["z1 = W1 a0 + b1"]
    Z1 --> A1["a1 = φ(z1)"]
    A1 --> Z2["z2 = W2 a1 + b2"]
    Z2 --> Y["ŷ = g(z2)"]
    Y --> L["loss ℓ(ŷ, y)"]
    L -. "δ2 = ŷ − y" .-> Z2
    Z2 -. "∇W2 = δ2 a1ᵀ" .-> W2G["grad W2, b2"]
    Z2 -. "W2ᵀ δ2" .-> A1
    A1 -. "δ1 = (W2ᵀ δ2) ⊙ φ′(z1)" .-> Z1
    Z1 -. "∇W1 = δ1 a0ᵀ" .-> W1G["grad W1, b1"]
```

Solid arrows are the forward pass; dotted arrows carry adjoints backwards along the same edges in reverse topological order.

## 11. Annotated pseudocode: reverse-mode AD on a tape

Backprop for MLPs is a special case of this generic routine. That generality is why frameworks can differentiate any architecture.

```
FORWARD(inputs, program):
    tape ← []                                      # Wengert list of executed primitive ops
    for each primitive op u = f(v₁, …, v_k) in program order:
        val[u] ← f(val[v₁], …, val[v_k])
        tape.append((u, f, [v₁..v_k]))             # keep inputs: needed for local derivatives
    return val[output], tape

BACKWARD(tape, output):
    adj[·] ← 0;  adj[output] ← 1                   # ∂ℓ/∂ℓ = 1; adjoint = ∂ℓ/∂node
    for (u, f, args) in reversed(tape):            # reverse topological order
        for each argument vⱼ in args:
            adj[vⱼ] += adj[u] · ∂f/∂vⱼ(val[args])  # vector–Jacobian product, never a full Jacobian
    return adj[parameters]                          # = ∇_θ ℓ; cost O(cost of FORWARD)

# MLP instance:  for u = W a (matmul):  adj[W] += adj[u] aᵀ ;  adj[a] += Wᵀ adj[u]
#                for u = φ(z) (elementwise): adj[z] += adj[u] ⊙ φ′(z)
# These two rules, applied in reverse layer order, ARE the δ recursion of Level 4.
```

## 12. Synthesis

The MLP couples two separable ideas. The first is a **representation**: compositions of affine maps and a non-polynomial nonlinearity, dense in C(K) and exponentially more efficient with depth for some function classes. The second is an **algorithm**: reverse-mode AD, which computes an exact gradient for a constant-factor overhead in time and a linear overhead in memory. Everything hard about MLPs sits between the two. The objective is non-convex and NP-hard in the worst case, only stationarity is guaranteed, and initialization, normalization and the optimizer determine whether the reachable minima are good ones. Why those minima generalize is still only partly explained by classical capacity theory.
