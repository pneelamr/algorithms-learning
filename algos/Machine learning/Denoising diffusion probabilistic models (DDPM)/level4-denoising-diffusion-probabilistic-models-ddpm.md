# Denoising diffusion probabilistic models (DDPM) — Level 4: Undergraduate CS

> **Example problems:** Image generation, Image inpainting and super-resolution, Text-to-image synthesis  ·  **Type:** Unsupervised — generative modeling (diffusion)  ·  **Guarantee:** Training maximizes a variational lower bound on log-likelihood (simplified to a noise-prediction squared error); no global-optimum guarantee; sampling needs T sequential network evaluations (T = 1000 in DDPM)
> **Used for:** Generating images, audio and other data by learning to reverse a gradual noising process
> **Level 4 of 6** — undergrad: precise forward/reverse processes, the ε-parametrization and L_simple, training and sampling pseudocode, Big-O, Python, mermaid. See sibling files for other levels.

---

## Problem statement

**Input:** samples x₀ ∈ ℝᴰ from an unknown data distribution q(x₀); for images, pixels are scaled to [−1, 1] and D = H·W·3.

**Output:** a sampler whose outputs are distributed approximately like q(x₀).

**Forward (noising) process.** This is fixed and has no parameters. Choose a variance schedule β₁, …, β_T ∈ (0, 1) (DDPM: T = 1000, linear from β₁ = 10⁻⁴ to β_T = 0.02):

  q(x_t | x_{t−1}) = N(x_t; √(1 − β_t)·x_{t−1}, β_t·I).

With α_t = 1 − β_t and ᾱ_t = Π_{s≤t} α_s, the marginal has a closed form:

  q(x_t | x₀) = N(x_t; √ᾱ_t·x₀, (1 − ᾱ_t)·I), i.e. x_t = √ᾱ_t·x₀ + √(1 − ᾱ_t)·ε with ε ∼ N(0, I).

**Reverse (generative) process.** This is learned:

  p(x_T) = N(0, I),  p_θ(x_{t−1} | x_t) = N(x_{t−1}; μ_θ(x_t, t), σ_t²·I),

with σ_t² fixed to β_t (or to β̃_t = β_t(1 − ᾱ_{t−1})/(1 − ᾱ_t); the paper reports similar results for both).

**ε-parametrization.** A network ε_θ(x_t, t) predicts the noise, and the mean is

  μ_θ(x_t, t) = (1/√α_t)·(x_t − (β_t/√(1 − ᾱ_t))·ε_θ(x_t, t)).

**Objective.** The paper's simplified loss, a reweighted variational bound (Level 5), is

  L_simple(θ) = E_{t ∼ U{1..T}, x₀ ∼ q, ε ∼ N(0,I)} ‖ε − ε_θ(√ᾱ_t·x₀ + √(1 − ᾱ_t)·ε, t)‖².

## Pseudocode

```
TRAIN(dataset, ε_θ, T, β_1..β_T):
    precompute α_t = 1 − β_t, ᾱ_t = Π_{s≤t} α_s
    repeat until converged:
        x₀ ← minibatch of data in [−1, 1]
        t  ← uniform integer in 1..T (one per example)
        ε  ← N(0, I), same shape as x₀
        x_t ← √ᾱ_t · x₀ + √(1 − ᾱ_t) · ε             # jump straight to step t
        loss ← mean ‖ε − ε_θ(x_t, t)‖²                  # L_simple
        θ ← Adam(θ, ∇loss)                              # lr 2e-4; keep an EMA of θ (decay 0.9999)

SAMPLE(ε_θ, T):
    x_T ← N(0, I)
    for t = T, T−1, …, 1:
        z ← N(0, I) if t > 1 else 0
        x_{t−1} ← (1/√α_t) · (x_t − (β_t / √(1 − ᾱ_t)) · ε_θ(x_t, t)) + σ_t · z
    return x₀                                            # often clipped to [−1, 1], then mapped to 0..255
```

These are Algorithms 1 and 2 of Ho, Jain & Abbeel (2020).

## Complexity

Let C be the cost of one network evaluation on one input (for a U-Net, roughly linear in D times the channel widths squared, plus attention at low resolutions).

| Phase | Time | Memory beyond the network |
|---|---|---|
| One training example | O(C) forward + backward, **independent of T** (random t, closed-form x_t) | O(D) plus activations |
| Precomputing the schedule | O(T) | O(T) |
| Sampling one image | **O(T·C)**, strictly sequential in t | O(D) |
| Sampling a batch of B | O(T·B·C), parallel across the batch | O(B·D) |

**Training is cheap per step; sampling is expensive.** A GAN or VAE generates with one network pass; DDPM needs T = 1000. The paper's CIFAR-10 model took 17 seconds for a batch of 256 images on a TPU v3-8. Striding through a subset of steps (Level 5) or a different sampler (DDIM, Level 6) cuts this to tens of steps.

**Check against Level 3.** With the linear schedule, ᾱ_T = 4.04 × 10⁻⁵, so x_T keeps √ᾱ_T = 0.0064 of the signal. The prior-matching term KL(q(x_T | x₀) ‖ N(0, I)) is ≈ 2 × 10⁻⁵ nats per dimension for a pixel at ±1: negligible, which is why the paper constrains schedules so that L_T ≈ 0. Signal-to-noise ratio ᾱ_t/(1 − ᾱ_t) crosses 1 at t ≈ 260.

## Correctness intuition

- **The forward process destroys information gradually and ends at a known distribution.** Because ᾱ_T ≈ 0, q(x_T) ≈ N(0, I) whatever the data, so the generator can start there.
- **Small steps make Gaussian reverse steps valid.** When β_t is small, the true reverse conditional q(x_{t−1} | x_t) is itself close to Gaussian. That's why a Gaussian p_θ with a learned mean is a good model of each reverse step (Sohl-Dickstein et al. 2015, building on Feller 1949).
- **Training targets are exact and cheap.** Conditioning on x₀ makes the reverse step tractable: q(x_{t−1} | x_t, x₀) is Gaussian in closed form (Level 5). The loss compares the model to this exact target, with no sampling of the chain during training.
- **Predicting noise = estimating the score.** The MSE-optimal predictor is ε*(x_t, t) = E[ε | x_t] = −√(1 − ᾱ_t)·∇_{x_t} log q(x_t) (Tweedie's formula). So each sampling step is a gradient step toward higher data density plus injected noise, i.e. annealed Langevin dynamics (Song & Ermon 2019).
- **Coarse to fine.** At large t only low-frequency structure survives the noise, so early reverse steps commit to layout and later ones to texture (Level 3's toy run committed between t = 400 and t = 300).

## Guarantees and reported results

- **Likelihood bound.** Training the true variational bound L gives an upper bound on −log p_θ(x₀). L_simple drops the bound's per-step weights, which improves samples but loosens the bound: on CIFAR-10, NLL ≤ 3.70 bits/dim when training L versus ≤ 3.75 with L_simple. Likelihood is competitive but not state of the art.
- **Sample quality.** CIFAR-10 (unconditional): Inception Score 9.46, FID **3.17**. LSUN 256×256: FID 4.90 (bedroom) and 7.89 (church), comparable to ProgressiveGAN.
- **No optimization guarantee.** The network is non-convex; the variational gap and the discretization error of finite T are not controlled by the method itself (Level 6 covers convergence theory).
- **Rate–distortion view.** More than half the lossless code length goes to imperceptible detail (rate 1.78 bits/dim, distortion 1.97 bits/dim on CIFAR-10), so diffusion models are better lossy compressors than likelihood models.

## In Python

```python
import torch, torch.nn.functional as F
from diffusers import DDPMPipeline, DDPMScheduler, UNet2DModel

# Sample from the authors' CIFAR-10 model (ported to diffusers)
pipe = DDPMPipeline.from_pretrained("google/ddpm-cifar10-32")
images = pipe(batch_size=4, generator=torch.manual_seed(0)).images   # 1000 U-Net passes → PIL images

# One training step from scratch
model = UNet2DModel(sample_size=32, in_channels=3, out_channels=3)
sched = DDPMScheduler(num_train_timesteps=1000)       # linear β from 1e-4 to 0.02, as in the paper
opt = torch.optim.Adam(model.parameters(), lr=2e-4)
x0 = torch.rand(8, 3, 32, 32) * 2 - 1                 # stand-in batch, scaled to [-1, 1]
t = torch.randint(0, 1000, (8,))                      # diffusers indexes steps 0..999
eps = torch.randn_like(x0)
xt = sched.add_noise(x0, eps, t)                      # √ᾱ·x0 + √(1−ᾱ)·ε
loss = F.mse_loss(model(xt, t).sample, eps)           # L_simple
loss.backward(); opt.step(); opt.zero_grad()
```

**Versions.** The authors' original implementation is in TensorFlow (`hojonathanho/diffusion` on GitHub). Hugging Face `diffusers` shipped `DDPMPipeline` and `DDPMScheduler` in its first feature release, 0.1.0 (July 2022). As of 0.43.0 (Nov 2026), `DDPMScheduler` still defaults to the paper's settings: 1000 steps, linear β from 0.0001 to 0.02, `variance_type="fixed_small"` (σ_t² = β̃_t), `prediction_type="epsilon"` and `clip_sample=True`. The `google/ddpm-cifar10-32` checkpoint is the CIFAR-10 model converted to `diffusers`.

## Control flow

```mermaid
flowchart TD
    subgraph TR["Training"]
        A["Sample image x0 from the dataset"] --> B["Sample step t uniformly from 1..T and noise ε"]
        B --> C["Form x_t = √ᾱ_t·x0 + √(1−ᾱ_t)·ε"]
        C --> D["Network predicts ε from x_t and t"]
        D --> E["Loss = squared error between ε and the prediction"]
        E --> F["Adam step; update EMA weights"]
        F --> G{"Converged?"}
        G -- no --> A
    end
    G -- yes --> H["Trained noise predictor (EMA weights)"]
    subgraph SA["Sampling"]
        H --> I["x_T from N(0, I); t = T"]
        I --> J["Predict ε at (x_t, t)"]
        J --> K["Mean: remove scaled ε, divide by √α_t"]
        K --> L{"t > 1?"}
        L -- yes --> M["Add σ_t·z; t = t − 1"]
        M --> J
        L -- no --> N["Output x0, clipped to [−1, 1]"]
    end
```

## Where it sits

- **Earlier in this registry:** *EM for Gaussian mixture models* is the closest classical ancestor. DDPM is a latent-variable model trained by maximizing a variational lower bound, the same bound that EM maximizes exactly. Level 3's two-image example is literally a two-component Gaussian mixture at every noise level. The *Multilayer perceptron (backpropagation)* entry supplies the training machinery; *PCA* connects through its probabilistic version (a linear-Gaussian latent model).
- **Architecture:** the noise predictor is a U-Net (convolutions with skip connections, self-attention at 16 × 16). Later models swap in a *Transformer* (DiT).
- **Later in this registry:** *Contrastive language–image pre-training (CLIP)* text embeddings condition text-to-image diffusion; *LoRA* is the standard way to fine-tune diffusion models to a style or subject; *RLHF*-style reward fine-tuning has been applied to diffusion models too.
- **Rivals:** GANs (one-pass sampling, unstable training), VAEs (one pass, blurrier samples), normalizing flows (exact likelihood, constrained architectures), and autoregressive image models (*GPT*-style, exact likelihood, slow per-pixel sampling).

## One-line summary

DDPM fixes a Gaussian noising chain with closed-form marginals, trains a network to predict the added noise at a random step with a squared error (a reweighted variational bound), and samples by running T = 1000 learned Gaussian denoising steps from pure noise: training costs O(C) per example, sampling O(T·C).
