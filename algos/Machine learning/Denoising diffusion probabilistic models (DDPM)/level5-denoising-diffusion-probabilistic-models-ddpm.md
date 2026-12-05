# Denoising diffusion probabilistic models (DDPM) — Level 5: Graduate

> **Example problems:** Image generation, Image inpainting and super-resolution, Text-to-image synthesis  ·  **Type:** Unsupervised — generative modeling (diffusion)  ·  **Guarantee:** Training maximizes a variational lower bound on log-likelihood (simplified to a noise-prediction squared error); no global-optimum guarantee; sampling needs T sequential network evaluations (T = 1000 in DDPM)
> **Used for:** Generating images, audio and other data by learning to reverse a gradual noising process
> **Level 5 of 6** — graduate: ELBO derivation, the Gaussian posterior, from KL to L_simple and its weights, Tweedie and score matching, variance and schedule choices, memorization of the empirical optimum, edge cases, optimizations. See sibling files for other levels.

---

## 1. Setup and notation

Data x₀ ∼ q(x₀) on ℝᴰ. Forward kernels q(x_t | x_{t−1}) = N(√α_t x_{t−1}, β_t I) for t = 1..T, with α_t = 1 − β_t and ᾱ_t = Π_{s≤t} α_s, so q(x_t | x₀) = N(√ᾱ_t x₀, (1 − ᾱ_t)I). The signal-to-noise ratio is SNR(t) = ᾱ_t/(1 − ᾱ_t), decreasing in t. The model is p_θ(x_{0:T}) = p(x_T) Π_t p_θ(x_{t−1} | x_t), with p(x_T) = N(0, I) and p_θ(x_{t−1} | x_t) = N(μ_θ(x_t, t), σ_t² I).

```mermaid
flowchart LR
    X0["x0: data"] -->|"q: add noise"| X1["x1"]
    X1 -->|"q"| X2["x2"]
    X2 -->|"q"| XD["…"]
    XD -->|"q"| XT["xT ≈ N(0, I)"]
    XT -.->|"p_θ: learned denoising"| XD
    XD -.->|"p_θ"| X2
    X2 -.->|"p_θ"| X1
    X1 -.->|"p_θ"| X0
```

## 2. The variational bound

DDPM is a latent-variable model with latents x_{1:T} and a **fixed** approximate posterior q(x_{1:T} | x₀): a hierarchical VAE whose encoder has no parameters. Jensen's inequality gives

  −log p_θ(x₀) ≤ E_q[−log p_θ(x_{0:T}) / q(x_{1:T} | x₀)] =: L.

**Decomposition.** By the Markov property, q(x_t | x_{t−1}) = q(x_t | x_{t−1}, x₀). Bayes' rule gives q(x_t | x_{t−1}, x₀) = q(x_{t−1} | x_t, x₀) q(x_t | x₀) / q(x_{t−1} | x₀). Substituting for t ≥ 2, the ratio q(x_t | x₀)/q(x_{t−1} | x₀) telescopes to q(x_T | x₀)/q(x₁ | x₀). Collecting terms:

  L = KL(q(x_T | x₀) ‖ p(x_T))  [L_T]  + Σ_{t=2}^{T} E_q KL(q(x_{t−1} | x_t, x₀) ‖ p_θ(x_{t−1} | x_t))  [L_{t−1}]  − E_q log p_θ(x₀ | x₁)  [L₀].

L_T has no parameters, and with the linear schedule it is ≈ 2 × 10⁻⁵ nats per dimension (ᾱ_T = 4.04 × 10⁻⁵). Every L_{t−1} compares two Gaussians, so the bound is computable in closed form, with no Monte Carlo over the chain beyond sampling t and x_t.

## 3. The forward posterior

**Proposition.** q(x_{t−1} | x_t, x₀) = N(μ̃_t(x_t, x₀), β̃_t I), with

  μ̃_t = (√ᾱ_{t−1} β_t / (1 − ᾱ_t))·x₀ + (√α_t (1 − ᾱ_{t−1}) / (1 − ᾱ_t))·x_t,  β̃_t = β_t (1 − ᾱ_{t−1}) / (1 − ᾱ_t).

*Proof sketch.* As a function of x_{t−1}, log q(x_t | x_{t−1}) + log q(x_{t−1} | x₀) is a quadratic: −½[α_t‖x_{t−1}‖²/β_t − 2√α_t x_tᵀx_{t−1}/β_t + ‖x_{t−1}‖²/(1 − ᾱ_{t−1}) − 2√ᾱ_{t−1} x₀ᵀx_{t−1}/(1 − ᾱ_{t−1})] + const. The precision is α_t/β_t + 1/(1 − ᾱ_{t−1}) = (1 − ᾱ_t)/(β_t(1 − ᾱ_{t−1})), using α_t(1 − ᾱ_{t−1}) + β_t = 1 − ᾱ_t. Inverting it gives β̃_t; precision⁻¹ × the linear coefficient gives μ̃_t. ∎

**Reparametrize by the noise.** Substitute x₀ = (x_t − √(1 − ᾱ_t) ε)/√ᾱ_t:

  μ̃_t = (1/√α_t)(x_t − (β_t / √(1 − ᾱ_t)) ε).

This motivates μ_θ = (1/√α_t)(x_t − (β_t/√(1 − ᾱ_t)) ε_θ(x_t, t)): the network only has to predict ε.

## 4. From KL to L_simple, and what the weights do

For Gaussians with the same fixed covariance σ_t² I, KL = ‖μ̃_t − μ_θ‖² / (2σ_t²) + const. With the ε-parametrization,

  L_{t−1} = λ_t · E‖ε − ε_θ(√ᾱ_t x₀ + √(1 − ᾱ_t) ε, t)‖² + const,  λ_t = β_t² / (2σ_t² α_t (1 − ᾱ_t)).

L_simple sets λ_t ≡ 1 (and treats t = 1 the same way). The weights it drops, for σ_t² = β_t (λ_t = β_t / (2α_t(1 − ᾱ_t))) and the linear schedule:

| t | 1 | 10 | 100 | 260 | 500 | 1000 |
|---|---|---|---|---|---|---|
| λ_t | 0.500 | 0.074 | 0.010 | 0.0053 | 0.0055 | 0.010 |

The true bound puts about **100× more weight** on the lowest-noise steps (imperceptible detail) than on mid-noise steps. L_simple flattens this. Relative to the bound, it **up-weights the hard, high-noise steps** where global structure is decided, which is why it improves FID (3.17) while slightly loosening the likelihood bound (3.75 vs 3.70 bits/dim). Kingma et al. (2021) generalize this: any positive weighting w(SNR) gives a valid objective, and the ELBO is the special case w ≡ 1 in their continuous-time parametrization.

**Variational Diffusion Models (Kingma, Salimans, Poole & Ho 2021).** In continuous time, the diffusion loss is −½ E_ε ∫ SNR′(t)·‖x₀ − x̂_θ(x_t; t)‖² dt. Changing variables to SNR shows the ELBO depends on the schedule **only through its endpoints** SNR(0) and SNR(1). The schedule's interior affects only the variance of the Monte Carlo estimate. This explains why schedule choice matters for sample quality (through the weighting and the discretization) but not for the continuous-time bound.

## 5. Noise prediction is score estimation (Tweedie)

**Proposition (Tweedie's formula).** For x_t = √ᾱ_t x₀ + √(1 − ᾱ_t) ε,

  E[ε | x_t] = −√(1 − ᾱ_t) ∇_{x_t} log q_t(x_t),  equivalently E[x₀ | x_t] = (x_t + (1 − ᾱ_t)∇ log q_t(x_t)) / √ᾱ_t.

*Proof.* q_t(x_t) = ∫ q(x₀) N(x_t; √ᾱ_t x₀, (1 − ᾱ_t)I) dx₀. Differentiate under the integral: ∇ log q_t(x_t) = E[−(x_t − √ᾱ_t x₀)/(1 − ᾱ_t) | x_t] = −E[ε | x_t]/√(1 − ᾱ_t). ∎

The L² minimizer of L_simple at each t is E[ε | x_t], so a perfectly trained ε_θ is a scaled **score** of the noised data. L_simple is therefore denoising score matching (Vincent 2011) summed over noise levels, the objective of NCSN (Song & Ermon 2019). The sampling step x_{t−1} = (1/√α_t)(x_t + β_t s_θ) + σ_t z, with s_θ = −ε_θ/√(1 − ᾱ_t), is a discretized step of the reverse-time SDE for the variance-preserving process (Song et al. 2021): a score-guided drift plus fresh noise, close in form to Langevin dynamics.

## 6. Design paradigm

Three equivalent readings:

1. **Hierarchical VAE with a fixed encoder** and T stochastic layers that share one decoder network (indexed by t). There is no posterior collapse, because the encoder isn't learned.
2. **Multi-scale denoising score matching plus annealed Langevin sampling.** A sequence of easy regression problems, one per noise level.
3. **Progressive lossy decoding.** Each reverse step reveals more bits about x₀, coarse to fine. The paper calls this a generalization of autoregressive decoding along a "frequency" ordering instead of pixel order.

What all three exploit: each subproblem (predict noise at one SNR) is a supervised regression with exact targets. Hard generative modelling is decomposed into T easy regressions.

## 7. Variance and schedule choices

- **Reverse variance.** σ_t² = β_t is optimal if x₀ ∼ N(0, I); σ_t² = β̃_t is optimal if x₀ is a single point. These bracket the reverse-process entropy, and both give similar samples at T = 1000. With fewer steps the choice matters. Learning an interpolation σ_t² = exp(v log β_t + (1 − v) log β̃_t) with a hybrid loss improves likelihood and allows ~50–100 sampling steps (Nichol & Dhariwal 2021). The optimal σ_t² has an analytic form given the score (Analytic-DPM; Bao et al. 2022).
- **Cosine schedule.** ᾱ_t = f(t)/f(0) with f(t) = cos²(((t/T) + s)/(1 + s)·π/2), s = 0.008 and β_t clipped at 0.999 (Nichol & Dhariwal 2021). The linear schedule destroys low-resolution images too early: its ᾱ is 0.078 at t = 500, versus 0.49 for the cosine schedule.
- **Terminal SNR.** The linear schedule leaves SNR(T) = 4 × 10⁻⁵ > 0, so training never sees pure noise while sampling starts from it. For high-resolution latents (where SNR is effectively higher) this biases samples toward medium brightness; enforcing zero terminal SNR (with v-prediction) fixes it (Lin et al. 2024).
- **Parametrization.** Predicting ε, x₀ or v = √ᾱ_t ε − √(1 − ᾱ_t) x₀ (Salimans & Ho 2022) gives the same optimum but different effective loss weights and numerical behaviour near the endpoints.

## 8. The empirical optimum memorizes

Let q be the empirical distribution of N training points {x⁽ⁱ⁾}. The exact minimizer of L_simple over all functions is

  ε*(x_t, t) = (x_t − √ᾱ_t Σᵢ wᵢ(x_t) x⁽ⁱ⁾)/√(1 − ᾱ_t),  wᵢ ∝ exp(−‖x_t − √ᾱ_t x⁽ⁱ⁾‖² / (2(1 − ᾱ_t))),

a softmax-weighted average of training points (Level 3's tanh rule is the N = 2 case). As t → 0, the weights concentrate on one point, so the reverse process driven by ε* outputs **training points only**. Level 3's 10,000 runs ended exactly on the two training images. Generalization therefore comes entirely from the network *failing* to fit ε* exactly: its inductive biases (convolutions, smoothness, limited capacity). This is the theoretical backdrop for observed memorization (Carlini et al. 2023; Somepalli et al. 2023) and for analyses of when diffusion models generalize (Kadkhodaie et al. 2024; Level 6).

## 9. Edge cases

- **Discrete data.** For a likelihood in bits/dim, L₀ uses a discretized Gaussian over the 256 pixel bins, with the edge bins extended to ±∞. Without it, a continuous density on discrete data is unbounded.
- **Clipping.** At sampling, predict x̂₀ = (x_t − √(1 − ᾱ_t) ε_θ)/√ᾱ_t, clip to [−1, 1], then use μ̃_t(x_t, x̂₀) (§3). This prevents drift outside the data range (the default in `diffusers`, `clip_sample=True`). Dynamic thresholding (Imagen) is a refinement for strong guidance.
- **Error amplification at high noise.** x̂₀ errors scale by √(1 − ᾱ_t)/√ᾱ_t (≈ 3.4 at t = 500; ≈ 157 at t = T). Early predictions are blurry means, and the small step size is what keeps sampling stable.
- **Overfitting.** CIFAR-10 needed dropout 0.1 and random horizontal flips; without dropout, samples showed overfitting artifacts.
- **EMA.** Samples come from an exponential moving average of the weights (decay 0.9999). Raw weights give noticeably worse samples.
- **Sampling-time distribution shift ("exposure bias").** At sampling, ε_θ sees its own imperfect x_t instead of true forward samples. Errors accumulate over T steps; input perturbation during training reduces this (Ning et al. 2023). *The size of the effect at scale is debated.*

## 10. Practical optimizations

- **Fewer steps.** Respace to a subsequence τ ⊂ {1..T} by recomputing β from ᾱ_τ. Use learned variances (§7) or deterministic DDIM updates (Song, Meng & Ermon 2021), or high-order ODE solvers on the probability-flow ODE (DPM-Solver; Lu et al. 2022) for 10–25 steps.
- **Latent diffusion.** Diffuse in a pretrained autoencoder's latent space, for example a 4 × 64 × 64 latent for a 512 × 512 × 3 image (Stable Diffusion; Rombach et al. 2022).
- **Distillation.** Progressive distillation halves the step count repeatedly (Salimans & Ho 2022); consistency models map any x_t to x₀ in one step (Song et al. 2023).
- **Systems.** Mixed precision, fused attention in the U-Net, importance-sampling t to cut loss variance, and batching across many samples (sampling is embarrassingly parallel across the batch).

## 11. Annotated pseudocode: respaced, clipped ancestral sampling

```
SAMPLE_RESPACED(ε_θ, ᾱ_1..ᾱ_T, K steps, clip = True):
    τ ← K evenly spaced steps from T down to 1      # e.g. K = 100 instead of 1000
    x ← N(0, I)
    for k = 1..K:
        t ← τ_k;  t' ← τ_{k+1} (or 0 if k = K);  ᾱ' ← ᾱ_{t'} (ᾱ_0 = 1)
        ε̂ ← ε_θ(x, t)                               # one network call per kept step
        x̂₀ ← (x − √(1 − ᾱ_t)·ε̂) / √ᾱ_t               # Tweedie estimate of the clean image
        if clip: x̂₀ ← clamp(x̂₀, −1, 1)              # keep the estimate in the data range
        β ← 1 − ᾱ_t / ᾱ'                              # effective β for the jump t → t'
        mean ← (√ᾱ'·β / (1 − ᾱ_t))·x̂₀ + (√(1 − β)(1 − ᾱ') / (1 − ᾱ_t))·x     # μ̃ from §3
        var  ← β·(1 − ᾱ') / (1 − ᾱ_t)                # β̃ for the jump ("fixed_small")
        x ← mean + √var · N(0, I) if t' > 0 else mean
    return x
```

With K = T this is exactly DDPM's sampler, rewritten through x̂₀ (algebraically identical before clipping).

## 12. Complexity derivation

- **Training:** each step costs one forward and backward pass, O(C), on a single random t, so the cost per epoch is independent of T. Convergence needs many steps (800k at batch 128 on CIFAR-10) because each example sees only one noise level per visit, which is high-variance.
- **Sampling:** K·C sequentially for K steps. Memory O(D) plus the network, with no growing state, unlike a KV cache.
- **Likelihood evaluation:** the bound needs all T terms, so T·C per example (or an unbiased Monte Carlo estimate over t). An exact likelihood via the probability-flow ODE needs an ODE solve with a trace estimator (Song et al. 2021).

## 13. Synthesis

DDPM turns generative modelling into a stack of Gaussian regression problems. The fixed noising chain has closed-form marginals and posteriors, so the ELBO reduces to weighted noise-prediction errors. Tweedie identifies the optimal noise predictor with the score, which ties the method to score matching and to Langevin and SDE sampling. Dropping the weights trades likelihood for sample quality. The method's cost is sequential sampling. Its theoretical puzzle is that the exact optimum memorizes, so all of its generalization comes from the inductive bias of the network.
