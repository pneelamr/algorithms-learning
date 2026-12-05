# Denoising diffusion probabilistic models (DDPM) — Level 3: High-school student

> **Example problems:** Image generation, Image inpainting and super-resolution, Text-to-image synthesis  ·  **Type:** Unsupervised — generative modeling (diffusion)  ·  **Guarantee:** Training maximizes a variational lower bound on log-likelihood (simplified to a noise-prediction squared error); no global-optimum guarantee; sampling needs T sequential network evaluations (T = 1000 in DDPM)
> **Used for:** Generating images, audio and other data by learning to reverse a gradual noising process
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Real images have thousands of numbers (a small 32 × 32 colour image has 3,072). Ours have **2 pixels**, each a brightness from −1 (black) to +1 (white). The training set has just two images:

| Image | Pixel 1 | Pixel 2 | Looks like |
|---|---|---|---|
| A | +1 | −1 | white, black |
| B | −1 | +1 | black, white |

The pattern to learn: **the two pixels are always opposite**. A good generator should produce A-like or B-like images, never white-white or black-black. We use the real DDPM settings: **T = 1,000** noise steps.

## Step 1 — The noise schedule

At step t, a small amount of noise β_t is mixed in. β_t grows evenly from **0.0001** at step 1 to **0.02** at step 1,000. Multiplying the "kept" fractions (1 − β) over all steps up to t gives ᾱ_t ("alpha-bar"). After t steps, the picture is

**x_t = √ᾱ_t × (original) + √(1 − ᾱ_t) × (random noise)**,

where the noise is a fresh bell-curve random number (average 0, spread 1) for each pixel.

| Step t | β_t | Signal kept, √ᾱ_t | Noise, √(1 − ᾱ_t) |
|---|---|---|---|
| 1 | 0.0001 | 0.9999 | 0.010 |
| 10 | 0.0003 | 0.9991 | 0.044 |
| 100 | 0.0021 | 0.947 | 0.321 |
| 250 | 0.0051 | 0.724 | 0.690 |
| 500 | 0.0100 | 0.280 | 0.960 |
| 750 | 0.0150 | 0.058 | 0.998 |
| 1,000 | 0.0200 | **0.0064** | 1.000 |

Noise overtakes signal at about step 260. By step 1,000 less than 1% of the original is left: it's essentially pure static.

## Step 2 — Jump straight to any step

Thanks to the formula, we don't need to add noise 500 times to reach step 500. Take image A = (1, −1) and one draw of noise ε = (0.4, −1.1):

| Step | Calculation (pixel 1) | x_t |
|---|---|---|
| 100 | 0.947 × 1 + 0.321 × 0.4 | **(1.075, −1.300)** |
| 500 | 0.280 × 1 + 0.960 × 0.4 | **(0.664, −1.336)** |
| 1,000 | 0.0064 × 1 + 1.000 × 0.4 | **(0.406, −1.106)** |

At step 100 you can still see A (pixel 1 bright, pixel 2 dark). By step 1,000 the numbers are basically just the noise.

## Step 3 — The training quiz: "what noise was added?"

The network is shown x₅₀₀ = (0.664, −1.336) and the step number 500. It must guess ε. Suppose it guesses ε̂ = (0.2, −0.9). The loss is the average squared error:

loss = [(0.4 − 0.2)² + (−1.1 − (−0.9))²] / 2 = (0.04 + 0.04) / 2 = **0.04**.

Training nudges the network's weights to make this smaller, over millions of random (image, step, noise) quizzes.

A noise guess is also an image guess, because x_t = signal + noise. Undo the formula:

x̂₀ = (x_t − 0.960 × ε̂) / 0.280 = **(1.685, −1.685)**.

The true answer is (1, −1). The guess has the right *pattern* but the wrong size: at step 500 the signal is only 28% of the mix, so every error in the noise guess gets multiplied by 0.960 / 0.280 ≈ **3.4**. With the exact noise, you'd get back (1, −1) exactly.

## Step 4 — One clean-up step

To go from step t to step t − 1, DDPM removes a sliver of the predicted noise, rescales, and adds a pinch of fresh randomness z:

**x_{t−1} = (1/√(1 − β_t)) × (x_t − (β_t / √(1 − ᾱ_t)) × ε̂) + √β_t × z**

At t = 500: 1/√(1 − β) = 1.00506, β / √(1 − ᾱ) = 0.01046 and √β = 0.1002. Using ε̂ = (0.2, −0.9) and fresh randomness z = (0.5, −0.3):

- Remove noise and rescale: 1.00506 × (0.664 − 0.01046 × 0.2) = 0.6656 and 1.00506 × (−1.336 + 0.01046 × 0.9) = −1.3335.
- Add the pinch: x₄₉₉ = (0.6656 + 0.1002 × 0.5, −1.3335 + 0.1002 × (−0.3)) = **(0.716, −1.364)**.

One step barely changes anything. That's the point: each step is an easy, small move, and a thousand of them add up.

## Step 5 — A whole journey with a perfect noise-spotter

For our 2-image dataset, the *best possible* noise guess can be worked out exactly. Given x_t, compare how likely it is to have come from A versus B, then blend. The resulting **belief** m runs from −1 ("surely B") to +1 ("surely A"):

m = tanh(√ᾱ_t × (pixel 1 − pixel 2) / (1 − ᾱ_t)),

and the best guess of the clean image is (m, −m). Here's one journey from pure static down to step 0 (random draws from Python's `random.Random(2)`):

| Step t | x_t | Belief m | What's happening |
|---|---|---|---|
| 1,000 | (2.338, −0.663) | 0.019 | Pure static; no idea yet |
| 800 | (−0.027, −1.217) | 0.047 | Still undecided |
| 600 | (0.268, 0.095) | 0.028 | Still undecided |
| 500 | (−0.460, 0.372) | −0.248 | Leaning B… |
| 400 | (0.465, 0.133) | 0.180 | …now leaning A |
| 300 | (1.507, −1.629) | **0.997** | Committed to A |
| 200 | (1.330, −1.054) | 1.000 | Only details left |
| 100 | (0.433, −0.875) | 1.000 | Noise draining away |
| 10 | (0.906, −1.002) | 1.000 | Almost clean |
| 0 | **(1.000, −1.000)** | | Image A |

The big decision (A or B) happens in the noisy middle, between steps 400 and 300; the last few hundred steps only polish. Real models behave the same way: layout and colour get settled early, fine texture late.

## Step 6 — Many journeys: did it learn the pattern?

Run 10,000 journeys from different static, and compare with a "pixel-by-pixel" spotter that knows each pixel is ±1 but not that the two pixels are linked:

| Final image | (+1, −1) = A | (−1, +1) = B | (+1, +1) | (−1, −1) |
|---|---|---|---|---|
| Perfect joint spotter | 4,983 | 5,017 | **0** | **0** |
| Pixel-by-pixel spotter | 2,501 | 2,482 | 2,518 | 2,499 |

The joint spotter produces only valid images, about half A and half B. The pixel-by-pixel spotter produces garbage half the time. In real photos, pixels are linked in complicated ways (edges, shapes, faces), and learning those links is the job of the big neural network (a U-Net) that guesses the noise.

## Step 7 — Scale it up

DDPM's CIFAR-10 model (Ho, Jain & Abbeel 2020):

- **images:** 32 × 32 colour = 3,072 numbers each, 50,000 training images;
- **network:** a U-Net with 35.7 million weights, told the step number t;
- **training:** 800,000 steps of batch 128, about 10.6 hours on a TPU v3-8;
- **result:** FID **3.17**. FID measures how far generated images' statistics are from real ones; lower is better, and 3.17 beat most models of the time;
- **sampling:** a batch of 256 images took 17 seconds, i.e. 1,000 network passes.

For 256 × 256 images (LSUN bedrooms, churches; CelebA-HQ faces) the network had 114 million weights.

## Why it works

- **Every step is easy.** Going from "slightly noisy" to "a bit less noisy" is a much simpler problem than drawing a picture from nothing. With small steps, each reverse step is close to a simple bell-curve nudge that a network can learn.
- **Guessing noise = guessing the image.** Since x_t is signal plus noise, predicting one gives the other (Step 3). So the network learns what real images look like at every noise level.
- **Coarse to fine.** At high noise only big structure survives, so early steps decide layout; later steps add detail (Step 5).
- **Randomness keeps variety.** Different starting static and the pinch of fresh noise at each step give different images.
- **One simple quiz.** Training is one network and a squared error, with no opponent network to balance as in GANs, so it's stable.

## Where it can go wrong

- **Slow.** A thousand network passes per image (Step 7). Later methods skip steps (Level 4 onward).
- **A *perfect* spotter only copies.** Our perfect spotter only ever produced the two training images exactly. A real network can't be perfect; its smoothness and limited size are what let it make *new* images. But big models do sometimes reproduce training images closely, a privacy and copyright problem.
- **Errors are magnified at high noise** (×3.4 at step 500, Step 3). This is tolerable because each step moves so little, but it's why early steps are blurry guesses.
- **The schedule matters.** With too few steps or too-large β, the reverse steps stop being small nudges and samples get worse.
- **Step 1,000 isn't perfectly pure noise** (0.0064 of signal remains), a small mismatch between training and the pure static used to start sampling. Later work fixed this.
