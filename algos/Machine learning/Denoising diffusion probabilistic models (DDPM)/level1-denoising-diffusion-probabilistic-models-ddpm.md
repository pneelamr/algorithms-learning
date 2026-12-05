# Denoising diffusion probabilistic models (DDPM) — Level 1: ELI5

> **Example problems:** Image generation, Image inpainting and super-resolution, Text-to-image synthesis  ·  **Type:** Unsupervised — generative modeling (diffusion)  ·  **Guarantee:** Training maximizes a variational lower bound on log-likelihood (simplified to a noise-prediction squared error); no global-optimum guarantee; sampling needs T sequential network evaluations (T = 1000 in DDPM)
> **Used for:** Generating images, audio and other data by learning to reverse a gradual noising process
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine taking a photo and sprinkling a tiny bit of TV static on it, then a bit more, and more, until it's nothing but fuzzy snow. A diffusion model is a computer that practises the **opposite**: it looks at a slightly snowy picture and learns to wipe away just a little of the snow.

Once it's good at that, you hand it a screen of pure snow, and it wipes, and wipes, and wipes, a thousand tiny times, until a **brand-new picture** appears that nobody ever took.
