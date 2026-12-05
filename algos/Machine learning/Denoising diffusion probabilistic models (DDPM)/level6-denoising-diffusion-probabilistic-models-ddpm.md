# Denoising diffusion probabilistic models (DDPM) — Level 6: Researcher / frontier

> **Example problems:** Image generation, Image inpainting and super-resolution, Text-to-image synthesis  ·  **Type:** Unsupervised — generative modeling (diffusion)  ·  **Guarantee:** Training maximizes a variational lower bound on log-likelihood (simplified to a noise-prediction squared error); no global-optimum guarantee; sampling needs T sequential network evaluations (T = 1000 in DDPM)
> **Used for:** Generating images, audio and other data by learning to reverse a gradual noising process
> **Level 6 of 6** — researcher: the SDE / flow-matching unification, fast sampling, guidance and text-to-image, other domains, discrete diffusion, reward fine-tuning, convergence and generalization theory, open problems, references, related problems. See sibling files for other levels.

---

## 1. Position: from a 2015 idea to the default generative paradigm

Diffusion probabilistic models were introduced by Sohl-Dickstein, Weiss, Maheswaranathan & Ganguli (2015) and lay mostly dormant. Two lines revived them:

- **Score-based models:** Song & Ermon (2019) trained noise-conditional score networks and sampled with annealed Langevin dynamics.
- **DDPM:** Ho, Jain & Abbeel (2020) showed that a noise-prediction loss with a U-Net reaches GAN-level image quality (CIFAR-10 FID 3.17).

Within two years, diffusion models had beaten GANs on ImageNet and become the engine of text-to-image systems; they now also generate video, audio, 3-D content, molecules and robot actions. The research frontier is about **speed** (few-step generation), **control** (conditioning, guidance, reward alignment), **theory** (when sampling converges, why models generalize rather than memorize) and **new data types** (discrete tokens, scientific fields).

**Map of the field.**

```mermaid
flowchart TD
    NE["Nonequilibrium thermodynamics: Sohl-Dickstein et al. 2015"] --> DDPM["DDPM 2020: ε-prediction, L_simple, U-Net"]
    SM["Denoising score matching 2011; NCSN 2019"] --> DDPM
    DDPM --> SDE["Score SDEs and probability-flow ODE: Song et al. 2021"]
    SDE --> EDM["Design-space cleanup: EDM, Karras et al. 2022"]
    SDE --> FM["Flow matching, rectified flow, stochastic interpolants 2023"]
    DDPM --> IMP["Improved DDPM 2021: cosine schedule, learned variances"]
    IMP --> GUIDE["Classifier guidance 2021; classifier-free guidance 2021–22"]
    GUIDE --> T2I["Text-to-image: GLIDE, DALL·E 2, Imagen, Stable Diffusion 2022"]
    T2I --> DIT["Transformer backbones: DiT 2023; SD3 rectified-flow transformer 2024"]
    DDPM --> FAST["Fast sampling: DDIM 2021, DPM-Solver 2022, distillation 2022, consistency models 2023"]
    DDPM --> DISC["Discrete diffusion: D3PM 2021, SEDD, MDLM 2024, LLaDA 2025"]
    DDPM --> SCI["Science and control: proteins 2023, weather 2024, robot policies 2023"]
    DDPM --> THEORY["Theory: convergence given scores 2023–24; memorization vs generalization"]
```

## 2. Unification: SDEs, ODEs and flows

- **Score SDEs** (Song, Sohl-Dickstein, Kingma, Kumar, Ermon & Poole 2021). DDPM's chain is a discretization of the variance-preserving SDE dx = −½β(t)x dt + √β(t) dW; NCSN's is the variance-exploding one. Sampling reverses the SDE using the learned score. The **probability-flow ODE** dx = [f − ½g²∇log p_t] dt has the same marginals, giving deterministic sampling, latent-space interpolation and exact likelihoods (via the instantaneous change-of-variables formula).
- **EDM** (Karras, Aittala, Aila & Laine 2022) separated the design choices (noise-level parametrization σ(t), network preconditioning, loss weighting, sampler) and reported CIFAR-10 FID 1.97 unconditional / 1.79 class-conditional with 35 network evaluations, using a second-order Heun sampler.
- **Flow matching, rectified flow, stochastic interpolants** (Lipman, Chen, Ben-Hamu, Nickel & Le 2023; Liu, Gong & Liu 2023; Albergo & Vanden-Eijnden 2023). Regress a velocity field onto the conditional velocity of a chosen interpolation path between noise and data (e.g. straight lines x_t = (1 − t)x₀ + tε). Gaussian diffusion is the special case with a particular path and weighting. Straighter paths need fewer ODE steps. Stable Diffusion 3 trains a rectified-flow transformer (Esser et al. 2024).
- **Equivalences.** ε-, x₀-, v- and velocity-prediction differ only by time-dependent affine maps, so they are equivalent at the optimum and differ in effective loss weighting (Kingma & Gao 2023 analyse the weightings as ELBOs under data augmentation).

## 3. Fast sampling

| Approach | Idea | Typical steps | Reference |
|---|---|---|---|
| Respacing + learned variances | Skip steps; learn σ_t | 50–100 | Nichol & Dhariwal 2021 |
| DDIM | Non-Markovian forward process with the same marginals → deterministic update | 10–50 | Song, Meng & Ermon 2021 |
| ODE solvers | Exponential integrators / high-order solvers for the probability-flow ODE | 10–25 | DPM-Solver (Lu et al. 2022); EDM Heun sampler |
| Progressive distillation | Student matches two teacher steps in one, repeatedly | 4–8 | Salimans & Ho 2022 |
| Consistency models | Map any point on an ODE trajectory to its endpoint | 1–2 | Song, Dhariwal, Chen & Sutskever 2023 |
| Adversarial distillation | Distillation plus a GAN-style discriminator loss | 1–4 | Sauer et al. 2023 (SDXL Turbo) |
| Reflow | Straighten rectified-flow couplings, then distil | 1 | Liu et al. 2023 (InstaFlow) |

*Quality at one or two steps still generally trails multi-step sampling on fine detail and diversity; reported comparisons depend heavily on the metric and the guidance scale.*

## 4. Conditioning, guidance and text-to-image

- **Classifier guidance** (Dhariwal & Nichol 2021) adds s·∇log p_φ(y | x_t) from a noise-aware classifier; with an improved U-Net (ADM) this was the first to beat BigGAN on ImageNet FID ("Diffusion models beat GANs on image synthesis").
- **Classifier-free guidance** (Ho & Salimans; NeurIPS workshop 2021, arXiv 2022) trains one network conditionally and unconditionally (dropping the condition ~10–20% of the time) and extrapolates: ε̃ = (1 + w)ε(x_t, c) − wε(x_t). It trades diversity for fidelity and is used by almost every text-to-image system. *Guided sampling does not exactly sample the "sharpened" distribution p(x)p(c | x)^{w+1} it is often described as targeting; the discrepancy is an active topic.*
- **Text-to-image:** GLIDE (Nichol et al. 2022); DALL·E 2 / unCLIP, which generates CLIP image embeddings and then decodes them (Ramesh et al. 2022); Imagen, with a frozen T5 text encoder and cascaded super-resolution (Saharia et al. 2022); latent diffusion / Stable Diffusion, diffusing in an autoencoder latent space with cross-attention to text (Rombach et al. 2022); SDXL (Podell et al. 2023); DiT transformer backbones (Peebles & Xie 2023).
- **Editing and control:** SDEdit (noise then denoise a guide image; Meng et al. 2022), RePaint for inpainting (Lugmayr et al. 2022), SR3 for super-resolution (Saharia et al. 2022), ControlNet for spatial conditions such as edges and poses (Zhang, Rao & Agrawala 2023), and personalization with DreamBooth (Ruiz et al. 2023), textual inversion (Gal et al. 2023) and LoRA.
- **Inverse problems:** diffusion priors for deblurring, MRI and CT reconstruction via posterior sampling (DPS; Chung et al. 2023). *These are approximate posterior samplers with limited guarantees.*

## 5. Beyond images

- **Audio and speech:** WaveGrad (Chen et al. 2021), DiffWave (Kong et al. 2021).
- **Video:** Video Diffusion Models (Ho et al. 2022), then large latent video transformers; OpenAI's Sora (2024) was described only in a technical blog post. *Architecture and data details of commercial video models are largely unpublished.*
- **3-D:** DreamFusion's score distillation sampling optimizes a NeRF using a 2-D diffusion prior (Poole et al. 2023).
- **Science:** RFdiffusion designs protein backbones (Watson et al., Nature 2023); AlphaFold 3 replaced AlphaFold 2's structure module with a diffusion module (Abramson et al., Nature 2024); GenCast does probabilistic medium-range weather forecasting (Price et al., Nature). Molecules and materials: equivariant diffusion (Hoogeboom et al. 2022).
- **Control:** Diffusion Policy models robot action sequences as a conditional diffusion (Chi et al. 2023); planning with diffusion (Janner et al. 2022).
- **Discrete data and text:** absorbing and uniform discrete diffusion (D3PM; Austin et al. 2021), score-entropy discrete diffusion (SEDD; Lou, Meng & Ermon 2024), masked diffusion LMs whose ELBO is a weighted BERT-style loss (MDLM, Sahoo et al. 2024; MD4, Shi et al. 2024; see the *BERT* entry), scaled to 8B parameters in LLaDA (Nie et al. 2025). *Diffusion LMs promise parallel decoding; whether they match autoregressive quality per unit of inference compute at scale is unresolved.*

## 6. Reward and preference fine-tuning

Diffusion models can be fine-tuned toward rewards (aesthetics, prompt alignment, human preference):

- treating denoising as a multi-step MDP and applying policy gradients (DDPO, Black et al. 2024; DPOK, Fan et al. 2023);
- backpropagating through the sampler (DRaFT, Clark et al. 2024);
- adapting DPO to the diffusion ELBO (Diffusion-DPO, Wallace et al. 2024).

Reward hacking and loss of diversity are the familiar failure modes, mirroring *RLHF* for language models.

## 7. Theory

- **Convergence given an accurate score.** If the learned score has L² error ε_score at every noise level, DDPM-type samplers reach the data distribution in TV/KL with polynomial dependence on dimension and **no log-concavity assumption**. Key papers: Chen, Chewi, Li, Li, Salim & Zhang (2023, "Sampling is as easy as learning the score"); Lee, Lu & Tan (2023); Benton, De Bortoli, Doucet & Deligiannidis (2024, nearly linear in d). This explains why diffusion succeeds where classical Langevin MCMC struggles: the annealing through noise levels avoids metastability. Analyses of the deterministic ODE sampler followed (e.g. Chen et al. 2023; Li et al. 2024).
- **Statistical rates.** With score networks estimated from n samples, diffusion models can be minimax-optimal distribution estimators over Besov classes (Oko, Akiyama & Suzuki 2023). *Rates assume idealized function classes and optimization.*
- **Manifold data.** Real images concentrate near low-dimensional sets, where the score blows up as t → 0. Convergence under the manifold hypothesis (De Bortoli 2022) and early-stopping arguments address this.
- **Memorization vs generalization.** The exact minimizer on a finite dataset reproduces training points (Level 5, §8). Trained models do memorize duplicated images (Carlini et al. 2023; Somepalli et al. 2023), yet generalize when data is plentiful. Kadkhodaie, Guth, Simoncelli & Mallat (2024) show two networks trained on *disjoint* halves of a large dataset generate nearly identical images, evidence of genuine generalization, and attribute it to geometry-adaptive harmonic inductive biases. Kamb & Ganguli (2024–25) model convolutional diffusion as locally and equivariantly constrained score matching, which reproduces patch-mosaic "creativity". *A predictive theory of when memorization switches to generalization, as a function of dataset size and model capacity, is still developing.*
- **Likelihood.** Variational diffusion models (Kingma et al. 2021) gave then state-of-the-art likelihoods on CIFAR-10 and ImageNet. Better likelihood and better samples remain only loosely coupled.

## 8. Open problems

1. **One-step generation without quality loss.** Can a single network evaluation match many-step samplers in fidelity *and* diversity, with a principled (non-adversarial) objective?
2. **Theory of generalization.** Which architectural biases turn the memorizing empirical optimum into a generalizing model, and how much data is needed for a given resolution and dimension?
3. **Guidance done right.** Classifier-free guidance is a heuristic with known distortions (oversaturation, mode dropping). What is the correct way to sample from conditionally sharpened distributions, and how should the guidance scale depend on time?
4. **Discrete and mixed data.** Matching autoregressive models on text per unit of compute; principled diffusion over graphs, sets and mixed discrete–continuous structures (molecules, programs).
5. **Long, consistent video and 3-D.** Temporal coherence over minutes, physical plausibility, and controllability; how far learned generative models capture physics is unclear.
6. **Evaluation.** FID depends on an ImageNet-trained Inception network and correlates imperfectly with human judgement; alternatives (e.g. features from self-supervised encoders) and better text-image alignment metrics are not settled.
7. **Provenance, privacy and misuse.** Detecting generated media, watermarking, preventing training-data extraction, and handling copyrighted training data. These are technical problems with policy stakes.
8. **Efficient training.** Reducing the very large number of training steps; better t-sampling and loss weighting; data efficiency in scientific domains with small datasets.

## 9. References (seminal → modern)

- Vincent, P. (2011). *A connection between score matching and denoising autoencoders.*
- Sohl-Dickstein, J., Weiss, E., Maheswaranathan, N. & Ganguli, S. (2015). *Deep unsupervised learning using nonequilibrium thermodynamics.*
- Song, Y. & Ermon, S. (2019). *Generative modeling by estimating gradients of the data distribution.*
- Ho, J., Jain, A. & Abbeel, P. (2020). *Denoising diffusion probabilistic models.* NeurIPS.
- Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S. & Poole, B. (2021). *Score-based generative modeling through stochastic differential equations.*
- Song, J., Meng, C. & Ermon, S. (2021). *Denoising diffusion implicit models.*
- Nichol, A. & Dhariwal, P. (2021). *Improved denoising diffusion probabilistic models.*
- Dhariwal, P. & Nichol, A. (2021). *Diffusion models beat GANs on image synthesis.*
- Kingma, D. P., Salimans, T., Poole, B. & Ho, J. (2021). *Variational diffusion models.*
- Austin, J. et al. (2021). *Structured denoising diffusion models in discrete state-spaces.*
- Ho, J. & Salimans, T. (2022). *Classifier-free diffusion guidance.*
- Rombach, R., Blattmann, A., Lorenz, D., Esser, P. & Ommer, B. (2022). *High-resolution image synthesis with latent diffusion models.*
- Ramesh, A. et al. (2022). *Hierarchical text-conditional image generation with CLIP latents.*
- Saharia, C. et al. (2022). *Photorealistic text-to-image diffusion models with deep language understanding.* (Imagen.)
- Karras, T., Aittala, M., Aila, T. & Laine, S. (2022). *Elucidating the design space of diffusion-based generative models.*
- Lu, C. et al. (2022). *DPM-Solver: a fast ODE solver for diffusion probabilistic model sampling in around 10 steps.*
- Salimans, T. & Ho, J. (2022). *Progressive distillation for fast sampling of diffusion models.*
- Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M. & Le, M. (2023). *Flow matching for generative modeling.*
- Liu, X., Gong, C. & Liu, Q. (2023). *Flow straight and fast: learning to generate and transfer data with rectified flow.*
- Albergo, M. & Vanden-Eijnden, E. (2023). *Building normalizing flows with stochastic interpolants.*
- Song, Y., Dhariwal, P., Chen, M. & Sutskever, I. (2023). *Consistency models.*
- Peebles, W. & Xie, S. (2023). *Scalable diffusion models with transformers.* (DiT.)
- Chen, S., Chewi, S., Li, J., Li, Y., Salim, A. & Zhang, A. (2023). *Sampling is as easy as learning the score.*
- Carlini, N. et al. (2023). *Extracting training data from diffusion models.*
- Watson, J. L. et al. (2023). *De novo design of protein structure and function with RFdiffusion.* Nature.
- Benton, J., De Bortoli, V., Doucet, A. & Deligiannidis, G. (2024). *Nearly d-linear convergence bounds for diffusion models via stochastic localization.*
- Kadkhodaie, Z., Guth, F., Simoncelli, E. & Mallat, S. (2024). *Generalization in diffusion models arises from geometry-adaptive harmonic representations.*
- Esser, P. et al. (2024). *Scaling rectified flow transformers for high-resolution image synthesis.* (Stable Diffusion 3.)
- Lou, A., Meng, C. & Ermon, S. (2024). *Discrete diffusion modeling by estimating the ratios of the data distribution.* (SEDD.)
- Abramson, J. et al. (2024). *Accurate structure prediction of biomolecular interactions with AlphaFold 3.* Nature.

## 10. Links to related problems

- **In this registry (machine learning):**
  - *EM for Gaussian mixture models:* DDPM optimizes a variational bound on a latent-variable model; at every noise level a finite training set makes q(x_t) a Gaussian mixture, whose posterior responsibilities are exactly the optimal denoiser's weights (Level 5, §8).
  - *Principal component analysis (PCA):* for Gaussian data the optimal denoiser is a linear shrinkage along principal components; the forward noise swamps low-variance directions first (their signal-to-noise ratio ᾱλ/(1 − ᾱ) falls below 1 earliest), which underlies the coarse-to-fine ordering.
  - *Transformer (self-attention):* DiT and rectified-flow transformers replace the U-Net.
  - *Contrastive language–image pre-training (CLIP):* text/image embeddings for conditioning (unCLIP), guidance and filtering.
  - *Low-rank adaptation (LoRA):* the standard way to personalize diffusion models.
  - *BERT:* masked diffusion LMs make BERT's objective (with a random masking rate) a proper ELBO.
  - *Generative pre-trained transformer (GPT):* autoregression is the main rival paradigm for discrete data; diffusion LMs compete on parallel decoding.
  - *Reinforcement learning from human feedback (RLHF)* and *Proximal policy optimization (PPO):* reward fine-tuning of diffusion samplers (DDPO, Diffusion-DPO).
  - *Multilayer perceptron (backpropagation):* the training machinery; small MLP noise predictors suffice for low-dimensional toy problems like Level 3's.
- **Beyond the registry:** variational autoencoders, GANs, normalizing flows and continuous normalizing flows, score matching, Langevin MCMC and simulated annealing, optimal transport and Schrödinger bridges, stochastic localization, image restoration and inverse problems.

*Uncertainty flags:* commercial systems (Sora, many text-to-image products) publish few technical details. Figures for EDM, consistency models and LLaDA are from their own papers. The claim that classifier-free guidance does not sample its nominal target, the memorization–generalization theories, and the convergence rates (which assume accurate scores at all noise levels) are active research with evolving conclusions. GenCast's citation is given without a volume year because its online and print dates differ.
